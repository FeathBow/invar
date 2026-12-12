{-# LANGUAGE GHC2021 #-}

module LearnerReceipt (forge) where

import Invar.Learn.Worker.Resident qualified as Resident

-- Reject: [GHC-01928]
forge :: Resident.Receipt scope
forge = Resident.Receipt undefined undefined undefined undefined undefined
