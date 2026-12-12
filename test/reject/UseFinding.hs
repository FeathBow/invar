{-# LANGUAGE GHC2021 #-}

module UseFinding where

import Invar.Use qualified as U

-- Reject: [GHC-01928]
forge :: U.Finding
forge = U.Finding undefined undefined undefined undefined
