{-# LANGUAGE GHC2021 #-}

module Observation (forge) where

import Invar.Cohort qualified as C

-- Reject: [GHC-01928]
forge :: C.Observation scope
forge = C.Observation undefined undefined undefined
