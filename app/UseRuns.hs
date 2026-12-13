module UseRuns (observe) where

import Data.ByteString qualified as Bytes
import Invar.Use qualified as U
import Invar.Use.Runs qualified as Runs
import Numerical qualified

observe :: FilePath -> U.UseContract -> Bytes.ByteString -> IO (Either String U.Observed)
observe path contract bytes = do
    decoded <- Runs.decode bytes <$> Bytes.readFile path
    case decoded of
        Left problem -> pure (Left problem)
        Right entries -> case concat <$> traverse references entries of
            Left problem -> pure (Left problem)
            Right referenced -> do
                agreed <- Numerical.consistent referenced
                case agreed of
                    Left problem -> pure (Left problem)
                    Right () -> do
                        shared <- Numerical.batches referenced
                        cases <- traverse (build shared) entries
                        pure (either (Left . show) Right (U.observe (U.BoundRun (U.declaredDomain contract) (U.declaredMeasurement contract) cases)))
  where
    build shared (Runs.Entry key arguments repeated) =
        U.Case key <$> Numerical.readPair shared arguments <*> traverse (Numerical.readRun shared) repeated
    references (Runs.Entry _ arguments repeated) = do
        paired <- Numerical.pairReferences arguments
        repeats <- traverse Numerical.runReferences repeated
        pure (paired ++ concat repeats)
