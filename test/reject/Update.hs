{-# LANGUAGE GHC2021 #-}

module Update (forge) where

import Invar.Learn.Worker qualified as W

-- Reject: [GHC-01928]
forge :: W.Execution scope
forge = W.Execution undefined undefined undefined undefined
