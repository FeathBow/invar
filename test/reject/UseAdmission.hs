{-# LANGUAGE GHC2021 #-}

module UseAdmission where

import Invar.Use qualified as U

-- Reject: [GHC-01928]
forge :: U.Admission
forge = U.Admission undefined undefined undefined undefined
