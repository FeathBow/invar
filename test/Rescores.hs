{-# LANGUAGE OverloadedStrings #-}

module Rescores (rescores) where

import Calls (field, request, wire)
import Data.Aeson (Value (..), encode, object, (.=))
import Data.ByteString.Lazy qualified as Lazy
import Data.Either (isLeft)
import Data.Maybe (listToMaybe)
import Data.Text qualified as Text
import GHC.Float (castFloatToWord32)
import Hedgehog
import InferenceObservations qualified as Source
import Invar.History.Rescore qualified as Rescore
import Invar.Infer qualified as Infer
import Invar.Paths qualified as P
import Invar.Policy qualified as Policy
import Invar.Score qualified as Score
import Invar.Spec.Invocation qualified as V
import Scores (fixtureFor)

rescores :: Group
rescores =
    Group
        "Engine scores under an update's starting weights"
        [ ("a rescore replaces the engine side of a stale proximal pair and makes its forward weights match", once replaced)
        , ("a rescore of a sample that ran on the starting weights, of an unknown sample or of one sample twice is refused", once refused)
        , ("a manifest names generation, sample, binding, exit status and a log beside it", once listed)
        , ("a score is admitted only under the update's starting adapter on the engine's own implementation", once admitted)
        ]
  where
    once = withTests 1 . property

base, start, behavior :: String
base = replicate 64 '1'
start = replicate 64 'a'
behavior = replicate 64 'b'

path :: P.TokenPath
path = P.TokenPath [10, 11] [20, 21]

pair :: String -> P.Observation -> (P.Observation, P.Observation)
pair adapter learner = (learner, learner {P.forward = P.ForwardWeights base adapter, P.implementation = P.ImplementationId "engine", P.words = map castFloatToWord32 [-1, -2], P.execution = P.Execution 3 3 3 (replicate 64 '8'), P.provenance = P.Rollout 0 (P.provenanceName learner)})

learnerFor :: Text.Text -> P.Observation
learnerFor name = P.Observation (P.pathId path) (P.Rule 0.8 "processed" "none") (P.Input "Compute the answer." 17 2 0.8) (P.ForwardWeights base start) (P.ImplementationId "learner") Nothing (map castFloatToWord32 [-1, -1.5]) (P.Execution 7 7 7 (replicate 64 '9')) (P.Learner 1 0 name P.Proximal)

scoreFor :: Text.Text -> PropertyT IO P.Rescore
scoreFor name = do
    description <- evalEither (Policy.describe ("test-model", "test-revision") (start, replicate 64 'd', base, replicate 64 'e'))
    pure (P.Rescore name description (map castFloatToWord32 [-1, -1.5]) (P.Execution 40 41 42 (replicate 64 '4')))

replaced :: PropertyT IO ()
replaced = do
    let stale = pair behavior (learnerFor "s0")
        current = pair start (learnerFor "s1")
        observations = P.UpdateObservations [stale, current] [] []
    assert (uncurry (P.policyDifference P.SameWords) stale)
    score <- scoreFor "s0"
    updated <- evalEither (P.rescored [score] observations)
    (learner, engine) <- evalMaybe (listToMaybe (P.proximal updated))
    P.forward engine === P.forward learner
    P.words engine === P.rescoreWords score
    P.execution engine === P.rescoreExecution score
    P.implementation engine === P.ImplementationId "engine"
    P.implementationPolicy engine === Just (P.rescorePolicy score)
    P.provenance engine === P.Rescored 1 "s0"
    P.provenanceName engine === "s0"
    gap <- evalEither (P.measure learner engine)
    P.judge (P.Claim P.SameWords) learner engine === P.Satisfied gap
    assert (not (P.policyDifference P.SameWords learner engine))
    drop 1 (P.proximal updated) === [current]
    evalEither (P.rescored [] observations) >>= (=== observations)

refused :: PropertyT IO ()
refused = do
    let observations = P.UpdateObservations [pair behavior (learnerFor "s0"), pair start (learnerFor "s1")] [] []
    current <- scoreFor "s1"
    unknown <- scoreFor "s2"
    stale <- scoreFor "s0"
    assert (isLeft (P.rescored [current] observations))
    assert (isLeft (P.rescored [unknown] observations))
    assert (isLeft (P.rescored [stale, stale] observations))

listed :: PropertyT IO ()
listed = do
    let entry = object ["generation" .= (2 :: Int), "sample" .= ("q0/seed17" :: String), "call" .= (900 :: Int), "attempt" .= (901 :: Int), "instance" .= (902 :: Int), "exit_code" .= (0 :: Int), "log" .= ("scores/2-q0.jsonl" :: String)]
        document entries = Lazy.toStrict (encode (object ["format" .= ("invar-history-rescores-v1" :: String), "scores" .= entries]))
    parsed <- evalEither (Rescore.manifest "/runs/one/rescores.json" (document [entry]))
    parsed === [Rescore.Entry 2 "q0/seed17" (V.Binding (V.CallId 900) (V.AttemptId 901) (V.Instance 902)) 0 "/runs/one/scores/2-q0.jsonl"]
    assert (isLeft (Rescore.manifest "rescores.json" (Lazy.toStrict (encode (object ["format" .= ("invar-history-rescores-v0" :: String), "scores" .= [entry]])))))
    assert (isLeft (Rescore.manifest "rescores.json" (document [object ["generation" .= (0 :: Int), "sample" .= ("q0" :: String), "call" .= (1 :: Int), "attempt" .= (1 :: Int), "instance" .= (1 :: Int), "exit_code" .= (0 :: Int), "log" .= ("a" :: String)]])))
    assert (isLeft (Rescore.manifest "rescores.json" (document [object ["generation" .= (1 :: Int), "sample" .= ("q0" :: String), "call" .= (1 :: Int), "attempt" .= (1 :: Int), "instance" .= (1 :: Int), "exit_code" .= (0 :: Int), "log" .= ("a" :: String), "adapter" .= start]])))

admitted :: PropertyT IO ()
admitted = do
    original <- Source.fixture
    sourcePlan <- evalEither (Infer.prepare request)
    source <- evalEither (Source.admitted sourcePlan Source.bound (wire original))
    (call, events) <- fixtureFor original request
    expected <- evalEither (Score.admit call 0 (wire events))
    loaded <- evalMaybe (listToMaybe events)
    model <- textOf (field "model" loaded)
    revision <- textOf (field "revision" loaded)
    let engine = P.Side model revision (Infer.tokenizer request) (Infer.base request) (Infer.assembly request)
        entry = Rescore.Entry 1 "q0" (Score.binding call) 0 "unused"
    score <- evalEither (Rescore.admit engine (Infer.artifact request) source "s0" entry (wire events))
    P.rescoreSample score === "s0"
    P.rescoreWords score === Score.probabilityWords expected
    P.executionCall (P.rescoreExecution score) === 20
    Policy.adapter (P.rescorePolicy score) === Infer.artifact request
    assert (isLeft (Rescore.admit engine (replicate 64 '7') source "s0" entry (wire events)))
    assert (isLeft (Rescore.admit engine {P.sideAssembly = replicate 64 '7'} (Infer.artifact request) source "s0" entry (wire events)))
    assert (isLeft (Rescore.admit engine {P.sideBase = replicate 64 '7'} (Infer.artifact request) source "s0" entry (wire events)))
    assert (isLeft (Rescore.admit engine {P.sideTokenizer = replicate 64 '7'} (Infer.artifact request) source "s0" entry (wire events)))
    assert (isLeft (Rescore.admit engine {P.sideRevision = "another-revision"} (Infer.artifact request) source "s0" entry (wire events)))
    assert (isLeft (Rescore.admit engine (Infer.artifact request) source "s0" entry {Rescore.exitCode = 1} (wire events)))
    assert (isLeft (Rescore.admit engine (Infer.artifact request) source "s0" entry {Rescore.binding = V.Binding (V.CallId 30) (V.AttemptId 21) (V.Instance 22)} (wire events)))
  where
    textOf (String value) = pure (Text.unpack value)
    textOf _ = failure
