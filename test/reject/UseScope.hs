{-# LANGUAGE GHC2021 #-}

-- Reject: [GHC-01928]
module UseScope where

import Invar.Use

forge :: Scope
forge = Scope undefined undefined undefined undefined
