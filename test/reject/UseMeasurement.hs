{-# LANGUAGE GHC2021 #-}

-- Reject: [GHC-01928]
module UseMeasurement where

import Invar.Use.Measurement

forge :: Measurement
forge = Measurement undefined undefined undefined undefined undefined
