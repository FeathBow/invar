{-# LANGUAGE GHC2021 #-}

module ScoredNumerical (inspect) where

import Invar.Numerical qualified as N
import Invar.Paths qualified as P
import Invar.Score qualified as S

inspect :: N.Run -> N.Run -> S.Report -> Either N.ObservationError N.Finding
inspect reference candidate score = do
    observed <- N.observe (N.ScoredRun reference candidate [(N.Reference, score)])
    pure (N.establish (N.Claim (N.scope observed) (N.ScoredPath N.Reference (P.PathLogRatioWithin 0))) observed)
