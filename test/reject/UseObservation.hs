{-# LANGUAGE GHC2021 #-}

-- Reject: [GHC-01928]
module UseObservation where

import Invar.Use

forge :: Observed
forge = Observed undefined undefined undefined
