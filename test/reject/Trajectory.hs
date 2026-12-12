{-# LANGUAGE GHC2021 #-}

module Trajectory (forge) where

import Invar.Infer.Trajectory qualified as Trajectory

-- Reject: [GHC-01928]
forge :: Trajectory.Trajectory
forge = Trajectory.Trajectory undefined undefined undefined undefined
