{-# LANGUAGE GHC2021 #-}

module Learning (forge) where

import Invar.Learn qualified as L

-- Reject: [GHC-01928]
forge :: L.Plan scope
forge = L.Plan undefined undefined undefined undefined undefined
