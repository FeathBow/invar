{-# LANGUAGE OverloadedStrings #-}

module Invar.Use.Collection (Kind (..), Call (..), Collected (..), calls, binding, file, arguments, measurements, name) where

import Data.Aeson (Object, Value (..), encode, object, (.=))
import Data.ByteString.Lazy qualified as Lazy
import Data.Foldable (toList)
import Data.Map.Strict qualified as Map
import Data.Text qualified as Text
import Data.Text.Encoding qualified as Text
import Invar.Spec.Domain qualified as D
import Invar.Spec.Invocation qualified as V
import Invar.Spec.Numerical qualified as N
import Invar.Use.Contract qualified as C
import Invar.Use.Execution qualified as E
import Numeric.Natural (Natural)

data Kind = Score | Probe
    deriving (Eq, Show)

data Call = Call {kind :: Kind, input :: D.Input, path :: N.Side, target :: N.Side, steps :: [Natural], number :: Natural}
    deriving (Eq, Show)

data Collected = Collected {call :: Call, seconds :: Double, measurement :: Maybe Object}
    deriving (Eq, Show)

calls :: C.UseContract -> E.Collection -> Natural -> [Call]
calls contract collection first = zipWith ($) planned [first ..]
  where
    inputs = toList (D.declaredInputs (C.declaredDomain contract))
    planned =
        [Call Score selected scored (opposite scored) [] | scored <- E.scorePaths collection, selected <- inputs]
            ++ [Call Probe selected (E.probePath probe) implementation (E.probeSteps probe) | probe <- E.probes collection, selected <- inputs, implementation <- [N.Reference, N.Candidate]]
    opposite N.Reference = N.Candidate
    opposite N.Candidate = N.Reference

binding :: Call -> V.Binding
binding = V.ordinal . number

file :: Call -> FilePath
file selected = "logs/collection-" ++ show (number selected) ++ ".jsonl"

arguments :: [Collected] -> D.Key -> [(String, String)]
arguments collected key = concatMap scored [selected | selected <- own, kind selected == Score] ++ probed
  where
    own = [call value | value <- collected, D.inputKey (input (call value)) == key]
    scored selected = [(name (path selected) ++ "-score-" ++ field, value) | (field, value) <- endpoint selected]
    endpoint selected =
        let V.Binding (V.CallId called) (V.AttemptId attempt) (V.Instance instance') = binding selected
         in [("log", file selected), ("exit-code", "0"), ("call", show called), ("attempt", show attempt), ("instance", show instance')]
    probes = Map.fromList [((path selected, target selected), selected) | selected <- own, kind selected == Probe]
    sets =
        [ object ["path" .= name source, "steps" .= steps reference, "reference" .= endpointValue reference, "candidate" .= endpointValue candidate]
        | source <- [N.Reference, N.Candidate]
        , Just reference <- [Map.lookup (source, N.Reference) probes]
        , Just candidate <- [Map.lookup (source, N.Candidate) probes]
        ]
    endpointValue selected =
        let V.Binding (V.CallId called) (V.AttemptId attempt) (V.Instance instance') = binding selected
         in object ["log" .= file selected, "exit-code" .= ("0" :: String), "call" .= called, "attempt" .= attempt, "instance" .= instance']
    probed = [("probe-set", Text.unpack (Text.decodeUtf8 (Lazy.toStrict (encode sets)))) | not (null sets)]

measurements :: [Collected] -> [Value]
measurements collected =
    [ object ["call" .= number selected, "path" .= name (path selected), "target" .= name (target selected), "measurement" .= Object measured]
    | Collected selected _ (Just measured) <- collected
    ]

name :: N.Side -> String
name N.Reference = "reference"
name N.Candidate = "candidate"
