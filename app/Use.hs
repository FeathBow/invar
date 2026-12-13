{-# LANGUAGE OverloadedStrings #-}

module Use (run) where

import Data.Aeson (Value, encode, object, (.=))
import Data.ByteString qualified as Bytes
import Data.ByteString.Lazy.Char8 qualified as Lazy
import Data.Foldable (toList)
import Data.Map.Strict qualified as Map
import HistoryInput qualified
import Invar.History qualified as History
import Invar.Use qualified as U
import Invar.Use.Statistics qualified as Statistics
import NativeCodec qualified
import Options qualified as O
import System.Console.GetOpt (OptDescr, usageInfo)
import System.Exit (die)
import UsePlan qualified
import UsePrepare qualified
import UseRun qualified
import UseRuns qualified

run :: [String] -> IO ()
run ("plan" : supplied) = UsePlan.run supplied
run ("prepare" : supplied) = UsePrepare.run supplied
run ("run" : supplied) = UseRun.run supplied
run ["--help"] = putStrLn usage
run [_, "--help"] = putStrLn usage
run ("inspect" : supplied) = do
    fields <- either die pure (O.parse options supplied)
    (contract, bytes) <- readContract fields
    observed <- observe fields contract bytes
    Lazy.putStrLn (encode (U.describe observed))
run ("admit" : supplied) = do
    fields <- either die pure (O.parse options supplied)
    (contract, bytes) <- readContract fields
    observed <- observe fields contract bytes
    let found = U.establish (U.Required (U.scope observed) (U.criterion contract)) observed
        decision = U.admit contract found
    Lazy.putStrLn
        ( encode
            ( object
                [ "contract" .= U.describeContract contract
                , "observation" .= U.describe observed
                , "finding" .= U.describeFinding found
                , "decision" .= U.describeDecision decision
                , "bounds" .= [object ["metric" .= show metric, "bound" .= U.describeConfidence bound] | (metric, bound) <- U.bounds found]
                , "statistics" .= statistics contract observed
                ]
            )
        )
run _ = die usage

readContract :: O.Fields -> IO (U.UseContract, Bytes.ByteString)
readContract fields = do
    bytes <- readInput fields "contract"
    contract <- either die pure (U.decodeContract bytes)
    pure (contract, bytes)

observe :: O.Fields -> U.UseContract -> Bytes.ByteString -> IO U.Observed
observe fields contract bytes = do
    path <- either die pure (O.required fields "runs")
    observed <- UseRuns.observe path contract bytes >>= either die pure
    let requested = any (`Map.member` fields) ["history-run", "history-log"]
    attachments <-
        if not requested
            then pure []
            else do
                let selected = HistoryInput.select "history-" fields
                decoder <- either die pure (NativeCodec.select selected)
                (declared, output) <- HistoryInput.load selected
                admitted <- History.admit decoder declared output
                either die pure (History.paths admitted)
    let grouped = Map.toList (Map.fromListWith (++) [(U.Key generation name, [observation]) | (generation, name, observation) <- attachments])
    either die pure (U.withPaths grouped observed)

readInput :: O.Fields -> String -> IO Bytes.ByteString
readInput fields name = either die pure (O.required fields name) >>= Bytes.readFile

statistics :: U.UseContract -> U.Observed -> Maybe Value
statistics contract observed = do
    (population, budget, used) <- case [claim | claim <- U.lossClaims (U.scope observed) (U.criterion contract), increase claim] of
        [U.PopulationClaim _ population _ budget] -> Just (population, budget, Statistics.Hoeffding)
        [U.EmpiricalBernsteinClaim _ population _ budget] -> Just (population, budget, Statistics.EmpiricalBernstein)
        _ -> Nothing
    pairs <- traverse (\unit -> (,) <$> U.referenceLoss unit <*> U.candidateLoss unit) (toList (U.units observed))
    result <- Statistics.compare (U.regressionAlpha population) budget used pairs
    let (other, upper) = Statistics.alternative result
    pure
        ( object
            [ "units" .= Statistics.units result
            , "mean_increase" .= decimal (Statistics.meanIncrease result)
            , "alternative_bound" .= object ["method" .= show other, "upper" .= decimal upper]
            , "wald" .= object ["lower" .= decimal (Statistics.waldLower result), "upper" .= decimal (Statistics.waldUpper result), "equivalent" .= Statistics.equivalent result, "noninferior" .= Statistics.noninferior result]
            , "mcnemar" .= fmap (\test -> object ["worse" .= Statistics.worse test, "better" .= Statistics.better test, "one_sided" .= decimal (Statistics.oneSided test)]) (Statistics.mcnemar result)
            ]
        )
  where
    increase claim = case claim of
        U.PopulationClaim _ _ U.LossIncrease _ -> True
        U.EmpiricalBernsteinClaim _ _ U.LossIncrease _ -> True
        _ -> False
    decimal value = fromRational value :: Double

options :: [OptDescr (String, String)]
options = O.descriptions [("contract", "Explicit domain, optional measurement and requirements in invar-use-contract JSON"), ("runs", "JSON array of [cohort index, input key, paired-observation argument array, array of repeated candidate argument arrays, contract_sha256]")] ++ O.prefixed "history-" (HistoryInput.inputOptions ++ NativeCodec.options)

usage :: String
usage = usageInfo "Usage: invar use prepare --declaration FILE --execution FILE --output FILE\n       invar use plan --contract FILE --units N [assumptions]\n       invar use run --contract FILE --execution FILE --output DIRECTORY\n       invar use inspect --contract FILE --runs FILE\n       invar use admit --contract FILE --runs FILE\nprepare, plan and run print one JSON envelope; read its status and problems. Each has its own --help.\ninspect and admit read retained observations and execute no model. Run arguments use compare numerical's input options, without --relation or --budget. Repeated candidate argument arrays use the unprefixed request, binding, log and exit-code options. A training-inference path requirement also reads an admitted training history through the history- options, including --history-run. Paths resolve from the current directory.\nExit zero means the judgment was computed; inspect decision.status for conditional admission, violation or unknown. Declared external reliance is retained, not authenticated." options
