{-# LANGUAGE OverloadedStrings #-}

module Invar.Use.Decimal (Error (..), domain, method, bind) where

import Data.Bifunctor (first)
import Data.Map.Strict qualified as Map
import Invar.Reward qualified as Reward
import Invar.Reward.Program qualified as RewardProgram
import Invar.Spec.Artifact qualified as Artifact
import Invar.Spec.Domain qualified as D
import Invar.Spec.Measurement qualified as M
import Invar.Spec.Program qualified as Program
import Invar.Spec.Value (Scalar (..), Value (..))
import Invar.Use.Inputs qualified as Inputs
import Invar.Use.Observation qualified as Observation
import Invar.Workload qualified as Workload

data Error = InvalidInputs Inputs.Error | InvalidMethod M.Error
    deriving (Eq, Show)

domain :: Workload.Document -> Either Error D.Domain
domain = first InvalidInputs . Inputs.domain "exact-decimal workload" (Map.singleton "expected" . Atom . Number . Reward.expected . Workload.rule)

method :: Either Error M.Method
method = do
    checked <- either (Left . InvalidMethod . M.InvalidProgram) Right RewardProgram.checked
    either (Left . InvalidMethod) Right (M.prepare (M.MethodSpec (Artifact.bytes checked) sources "score" "exact-decimal/v1" 0 1 M.DecreasingLoss "One minus exact-decimal reward; truncation is loss one"))
  where
    sources = Map.fromList [(Program.Semantic "rule", M.Parameter "expected"), (Program.Semantic "response", M.ObservedField M.Response), (Program.Semantic "truncated", M.ObservedField M.Truncated)]

bind :: Workload.Document -> [Observation.Case] -> Either Error Observation.BoundRun
bind workload cases = Observation.BoundRun <$> domain workload <*> (Just <$> method) <*> pure cases
