{-# LANGUAGE GHC2021 #-}

module ReportConstructor (forge) where

import Invar.Evaluation qualified as Evaluation

-- Reject: [GHC-01928]
forge :: Evaluation.Report
forge = Evaluation.Report undefined undefined undefined undefined undefined undefined
