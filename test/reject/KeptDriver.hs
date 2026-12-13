{-# LANGUAGE GHC2021 #-}

module KeptDriver (mix) where

import Data.Kind (Type)
import Data.Map.Strict (Map)
import Invar.Infer.Trajectory (Trajectory)
import Invar.Rollout qualified as R
import Numeric.Natural (Natural)

-- Reject: [GHC-25897]
mix :: forall (first :: Type) (second :: Type). R.Driver first -> R.Options -> Map Natural Trajectory -> IO (Either R.Error (R.Batch second))
mix driver = R.runKept driver R.silent
