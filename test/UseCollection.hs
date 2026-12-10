{-# LANGUAGE OverloadedStrings #-}

module UseCollection (useCollection) where

import Data.Aeson (Value (..), eitherDecodeStrict, object, toJSON, (.=))
import Data.Aeson.KeyMap qualified as Fields
import Data.ByteString.Char8 qualified as Bytes
import Data.Foldable (toList)
import Data.Map.Strict qualified as Map
import Hedgehog
import Invar.Numerical qualified as N
import Invar.Use qualified as U
import Invar.Use.Collection qualified as C
import Invar.Use.Execution qualified as E
import UseAdmission (contractFor)
import UseFixture qualified as F

useCollection :: Group
useCollection =
    Group
        "Use run collection"
        [ ("scores and probes are numbered after the inference calls in plan order", once planned)
        , ("each input's run arguments name its own scores and complete probe pairs", once arguments)
        , ("the cost keeps each probe's admitted measurement with its call", once measurements)
        ]
  where
    once = withTests 1 . property

collection :: E.Collection
collection = E.Collection [N.Candidate] [E.ProbePlan N.Reference [0, 2]] (Map.fromList [(side, E.Scorer "mlx" "worker" "config" "adapter") | side <- [N.Reference, N.Candidate]])

planned :: PropertyT IO ()
planned = do
    contract <- F.fixture F.trials >>= contractFor
    let inputs = toList (U.declaredInputs (U.declaredDomain contract))
        calls = C.calls contract collection 7
        count = fromIntegral (length inputs)
    map C.number calls === [7 .. 7 + 3 * count - 1]
    [(C.kind call, C.input call, C.path call, C.target call, C.steps call) | call <- calls]
        === [(C.Score, input, N.Candidate, N.Reference, []) | input <- inputs]
            ++ [(C.Probe, input, N.Reference, target, [0, 2]) | input <- inputs, target <- [N.Reference, N.Candidate]]
    map C.file (take 1 calls) === ["logs/collection-7.jsonl"]
    C.calls contract E.emptyCollection 7 === []

arguments :: PropertyT IO ()
arguments = do
    contract <- F.fixture F.trials >>= contractFor
    let calls = C.calls contract collection 7
        collected = [C.Collected call 1 Nothing | call <- calls]
    first : second : _ <- pure (map U.inputKey (toList (U.declaredInputs (U.declaredDomain contract))))
    let flags = C.arguments collected first
        own = [call | call <- calls, U.inputKey (C.input call) == first]
    [score] <- pure [call | call <- own, C.kind call == C.Score]
    [reference, candidate] <- pure [call | call <- own, C.kind call == C.Probe]
    let endpoint call = object ["log" .= C.file call, "exit-code" .= ("0" :: String), "call" .= C.number call, "attempt" .= C.number call, "instance" .= C.number call]
    lookup "candidate-score-log" flags === Just (C.file score)
    [value | (key, value) <- flags, key `elem` ["candidate-score-call", "candidate-score-attempt", "candidate-score-instance"]] === replicate 3 (show (C.number score))
    lookup "reference-score-log" flags === Nothing
    set <- maybe failure pure (lookup "probe-set" flags)
    decoded <- evalEither (eitherDecodeStrict (Bytes.pack set))
    decoded === toJSON [object ["path" .= ("reference" :: String), "steps" .= [0, 2 :: Int], "reference" .= endpoint reference, "candidate" .= endpoint candidate]]
    assert (lookup "candidate-score-log" (C.arguments collected second) /= Just (C.file score))
    lookup "probe-set" (C.arguments (filter ((/= candidate) . C.call) collected) first) === Nothing

measurements :: PropertyT IO ()
measurements = do
    contract <- F.fixture F.trials >>= contractFor
    let calls = C.calls contract collection 7
        recorded = Fields.fromList [("stage", String "cross_score"), ("allocator", String "mlx")]
    probe : _ <- pure [call | call <- calls, C.kind call == C.Probe, C.target call == N.Candidate]
    let collected = [C.Collected call 1 (if call == probe then Just recorded else Nothing) | call <- calls]
    C.measurements collected === [object ["call" .= C.number probe, "path" .= ("reference" :: String), "target" .= ("candidate" :: String), "measurement" .= Object recorded]]
