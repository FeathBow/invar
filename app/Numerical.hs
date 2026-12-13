{-# LANGUAGE OverloadedStrings #-}

module Numerical (run, readPair, readRun, pairReferences, runReferences, consistent, batches) where

import Control.Monad (unless, when)
import Data.Aeson (FromJSON (..), Value (..), eitherDecodeStrict, encode, object, withObject, (.:), (.:?), (.=))
import Data.Aeson.Types (Parser)
import Data.ByteString qualified as Bytes
import Data.ByteString.Char8 qualified as TextBytes
import Data.ByteString.Lazy.Char8 qualified as Lazy
import Data.List (nub)
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Maybe (isJust, isNothing)
import InferenceInput qualified
import Invar.Infer.Observation qualified as Inference
import Invar.Numerical qualified as N
import Invar.Paths qualified as Paths
import Invar.Score qualified as Score
import Numeric.Natural (Natural)
import Options qualified as O
import System.Console.GetOpt (OptDescr, usageInfo)
import System.Directory (canonicalizePath)
import System.Exit (die)

run :: [String] -> IO ()
run ["--help"] = putStrLn usage
run supplied = do
    fields <- either die pure (O.parse options supplied)
    relation <- either die pure (selectedRelation fields)
    references <- either die pure (traverse (`reference` fields) ["reference-", "candidate-"])
    consistent references >>= either die pure
    shared <- batches references
    (suppliedPair, reports) <- pair shared fields
    observed <- either (die . show) pure (N.observeWith reports suppliedPair)
    let found = N.establish (N.Claim (N.scope observed) relation) observed
    Lazy.putStrLn (encode (object ["observation" .= N.describe observed, "finding" .= N.describeFinding found]))

readPair :: Map FilePath N.Batch -> [String] -> IO N.BoundRun
readPair shared supplied = either die pure (O.parse pairOptions supplied) >>= fmap fst . pair shared

readRun :: Map FilePath N.Batch -> [String] -> IO N.Run
readRun shared supplied = either die pure (O.parse runOptions supplied) >>= \fields -> input shared fields ""

runOptions :: [OptDescr (String, String)]
runOptions = inferenceRun ""

data ProbeEndpoint = ProbeEndpoint
    { endpointLog :: FilePath
    , endpointExit :: String
    , endpointCall :: Maybe Natural
    , endpointAttempt :: Maybe Natural
    , endpointInstance :: Maybe Natural
    }

instance FromJSON ProbeEndpoint where
    parseJSON = withObject "probe endpoint" $ \fields ->
        ProbeEndpoint
            <$> fields .: "log"
            <*> (fields .: "exit-code" :: Parser String)
            <*> fields .:? "call"
            <*> fields .:? "attempt"
            <*> fields .:? "instance"

data ProbeSet = ProbeSet
    { setPath :: N.Side
    , setSteps :: [Natural]
    , setReference :: ProbeEndpoint
    , setCandidate :: ProbeEndpoint
    }

instance FromJSON ProbeSet where
    parseJSON = withObject "probe set" $ \fields -> do
        path <- fields .: "path"
        selected <- case (path :: String) of
            "reference" -> pure N.Reference
            "candidate" -> pure N.Candidate
            _ -> fail "Probe path must be reference or candidate"
        ProbeSet selected <$> fields .: "steps" <*> fields .: "reference" <*> fields .: "candidate"

type Reference = (FilePath, (Maybe FilePath, Int))

pairReferences :: [String] -> Either String [Reference]
pairReferences supplied = do
    fields <- O.parse pairOptions supplied
    traverse (`reference` fields) ["reference-", "candidate-"]

runReferences :: [String] -> Either String [Reference]
runReferences supplied = O.parse runOptions supplied >>= fmap pure . reference ""

reference :: String -> O.Fields -> Either String Reference
reference prefix fields = do
    path <- O.required fields (prefix ++ "log")
    status <- O.numeric fields (prefix ++ "exit-code")
    pure (path, (O.optional fields (prefix ++ "calls"), status))

consistent :: [Reference] -> IO (Either String ())
consistent supplied = N.consistent <$> traverse canonical supplied

-- | Reads each batch log the references name, with its calls, once, keyed by its canonical path. Every run that
-- names the log takes its member from that one batch. Callers check the references with 'consistent' first.
batches :: [Reference] -> IO (Map FilePath N.Batch)
batches supplied = do
    located <- traverse canonical supplied
    Map.fromList <$> traverse load (Map.toList (Map.fromList [(path, (calls, status)) | (path, (Just calls, status)) <- located]))
  where
    load (path, (calls, status)) = do
        declared <- InferenceInput.readCalls calls
        bytes <- Bytes.readFile path
        pure (path, N.batched declared status bytes)

canonical :: Reference -> IO Reference
canonical (path, (batch, status)) = do
    located <- canonicalizePath path
    declared <- traverse canonicalizePath batch
    pure (located, (declared, status))

pair :: Map FilePath N.Batch -> O.Fields -> IO (N.BoundRun, (Inference.Report, Inference.Report))
pair shared fields = do
    left <- input shared fields "reference-"
    right <- input shared fields "candidate-"
    leftReport <- either (die . show) pure (N.admit N.Reference left)
    rightReport <- either (die . show) pure (N.admit N.Candidate right)
    referenceScores <- score fields N.Reference ((left, leftReport), right)
    candidateScores <- score fields N.Candidate ((right, rightReport), left)
    probes <- probeInputs fields ((left, leftReport), (right, rightReport))
    pure (N.ProbedRun left right (referenceScores ++ candidateScores) probes, (leftReport, rightReport))

input :: Map FilePath N.Batch -> O.Fields -> String -> IO N.Run
input shared fields prefix = do
    planned <- InferenceInput.declaredWith prefix fields
    binding <- either die pure (InferenceInput.bindingWith prefix fields)
    status <- either die pure (O.numeric fields (prefix ++ "exit-code"))
    path <- either die pure (O.required fields (prefix ++ "log"))
    recorded <- case O.optional fields (prefix ++ "calls") of
        Nothing -> N.Standalone status <$> Bytes.readFile path
        Just _ -> canonicalizePath path >>= \located -> maybe (die ("No batch was read for " ++ path)) (pure . N.Member) (Map.lookup located shared)
    pure (N.Run planned binding recorded)

score :: O.Fields -> N.Side -> ((N.Run, Inference.Report), N.Run) -> IO [(N.Side, Score.Report)]
score fields side (source, target) = do
    probes <- traverse (either die pure . eitherDecodeStrict . TextBytes.pack) (O.optional fields (prefix ++ "probe-steps"))
    maybe [] (\measured -> [(side, measured)]) <$> scoreInput fields prefix (source, target, probes)
  where
    prefix = case side of N.Reference -> "reference-score-"; N.Candidate -> "candidate-score-"

scoreInput :: O.Fields -> String -> ((N.Run, Inference.Report), N.Run, Maybe [Natural]) -> IO (Maybe Score.Report)
scoreInput fields prefix ((_, original), target, probes) = case O.optional fields (prefix ++ "log") of
    Nothing -> do
        when (any (\key -> isJust (O.optional fields (prefix ++ key))) ["call", "attempt", "instance", "exit-code", "probe-steps"]) (die ("Missing " ++ prefix ++ "log"))
        pure Nothing
    Just path -> do
        base <- either (die . show) pure (Score.prepare (Inference.source original) (Score.targetOf (N.planned target)))
        planned <- either (die . show) pure (maybe (Right base) (`Score.withProbe` base) probes)
        binding <- either die pure (InferenceInput.bindingWith prefix fields)
        call <- either (die . show) pure (Score.bind binding planned)
        status <- either die pure (O.numeric fields (prefix ++ "exit-code"))
        bytes <- Bytes.readFile path
        measured <- either (die . show) pure (Score.admit call status bytes)
        pure (Just measured)

probeInputs :: O.Fields -> ((N.Run, Inference.Report), (N.Run, Inference.Report)) -> IO [N.Probe]
probeInputs fields (left, right)
    | Just encoded <- O.optional fields "probe-set" = do
        when (present || isJust (O.optional fields "probe-steps")) (die "Probe logs cannot be supplied both as a probe set and with the single-probe options")
        sets <- either die pure (eitherDecodeStrict (TextBytes.pack encoded) :: Either String [ProbeSet])
        concat <$> traverse select sets
    | not present = do
        unless (isNothing (O.optional fields "probe-steps")) (die "Probe steps require probe execution inputs")
        pure []
    | otherwise = do
        side <- either die pure (probeSide fields)
        encoded <- either die pure (O.required fields "probe-steps")
        steps <- either die pure (eitherDecodeStrict (TextBytes.pack encoded))
        probe side steps
  where
    present = any (isJust . O.optional fields) [prefix ++ suffix | prefix <- ["reference-probe-", "candidate-probe-"], suffix <- ["log", "exit-code", "call", "attempt", "instance"]]
    probe side steps = do
        let source = case side of N.Reference -> left; N.Candidate -> right
        before <- scoreInput fields "reference-probe-" (source, fst left, Just steps)
        after <- scoreInput fields "candidate-probe-" (source, fst right, Just steps)
        pure ([N.Probe side N.Reference report | Just report <- [before]] ++ [N.Probe side N.Candidate report | Just report <- [after]])
    select set = probeWith (setPath set) (setSteps set) (endpointFields "reference-probe-" (setReference set)) (endpointFields "candidate-probe-" (setCandidate set))
    probeWith side steps referenceFields candidateFields = do
        let source = case side of N.Reference -> left; N.Candidate -> right
        before <- scoreInput referenceFields "reference-probe-" (source, fst left, Just steps)
        after <- scoreInput candidateFields "candidate-probe-" (source, fst right, Just steps)
        pure ([N.Probe side N.Reference report | Just report <- [before]] ++ [N.Probe side N.Candidate report | Just report <- [after]])
    endpointFields prefix selected =
        Map.fromList
            ( [(prefix ++ "log", endpointLog selected), (prefix ++ "exit-code", endpointExit selected)]
                ++ maybe [] (\value -> [(prefix ++ "call", show value)]) (endpointCall selected)
                ++ maybe [] (\value -> [(prefix ++ "attempt", show value)]) (endpointAttempt selected)
                ++ maybe [] (\value -> [(prefix ++ "instance", show value)]) (endpointInstance selected)
            )

probeSide :: O.Fields -> Either String N.Side
probeSide fields = case O.optional fields "probe-path" of
    Just selected -> parseSide selected
    Nothing -> case O.optional fields "probe-set" of
        Just encoded -> do
            sets <- eitherDecodeStrict (TextBytes.pack encoded) :: Either String [ProbeSet]
            case nub (map setPath sets) of
                [selected] -> Right selected
                [] -> Left "A probe set names no path"
                _ -> Left "A probe set with several paths needs --probe-path"
        Nothing -> Left "KL requires --probe-path or a probe set with one path"
  where
    parseSide "reference" = Right N.Reference
    parseSide "candidate" = Right N.Candidate
    parseSide _ = Left "Probe path must be reference or candidate"

selectedRelation :: O.Fields -> Either String N.Relation
selectedRelation fields = do
    selected <- O.required fields "relation"
    case selected of
        "tokens" -> exact N.SameTokens
        "behavior-bits" -> exact N.SameBehaviorBits
        "termination" -> exact N.SameTermination
        "prefix-log-ratio" -> N.PrefixLogRatioWithin <$> budget
        "path-log-ratio" -> N.PathLogRatioWithin <$> budget
        "reference-path-words" -> exact (N.ScoredPath N.Reference Paths.SameWords)
        "candidate-path-words" -> exact (N.ScoredPath N.Candidate Paths.SameWords)
        "reference-path-token-log-gap" -> N.ScoredPath N.Reference . Paths.PerTokenLogGapWithin <$> budget
        "candidate-path-token-log-gap" -> N.ScoredPath N.Candidate . Paths.PerTokenLogGapWithin <$> budget
        "reference-path-log-ratio" -> N.ScoredPath N.Reference . Paths.PathLogRatioWithin <$> budget
        "candidate-path-log-ratio" -> N.ScoredPath N.Candidate . Paths.PathLogRatioWithin <$> budget
        "kl-reference-candidate" -> N.FullVocabularyKLWithin <$> probeSide fields <*> pure N.ReferenceToCandidate <*> budget
        "kl-candidate-reference" -> N.FullVocabularyKLWithin <$> probeSide fields <*> pure N.CandidateToReference <*> budget
        "model-substitution" -> exact N.ModelSubstitution
        _ -> Left "Unknown numerical relation; see compare numerical --help"
  where
    exact relation = do
        unless (isNothing (O.optional fields "budget")) (Left "This relation does not consume a budget")
        pure relation
    budget = do
        supplied <- O.required fields "budget"
        decoded <- eitherDecodeStrict (TextBytes.pack supplied)
        case decoded of
            Number value -> Right (toRational value)
            _ -> Left "Expected a finite JSON number as the budget"

options :: [OptDescr (String, String)]
options =
    pairOptions
        ++ O.descriptions
            [ ("relation", "tokens | behavior-bits | termination | prefix-log-ratio | path-log-ratio | reference-path-words | candidate-path-words | reference-path-token-log-gap | candidate-path-token-log-gap | reference-path-log-ratio | candidate-path-log-ratio | kl-reference-candidate | kl-candidate-reference | model-substitution")
            , ("budget", "Exact decimal bound; log-ratio and token-log-gap bounds are absolute values in natural-log units")
            ]

pairOptions :: [OptDescr (String, String)]
pairOptions =
    concatMap inferenceRun ["reference-", "candidate-"]
        ++ concatMap scored ["reference-score-", "candidate-score-"]
        ++ concatMap probed ["reference-probe-", "candidate-probe-"]
        ++ O.descriptions
            [ ("probe-path", "reference | candidate: source path for the KL claim; optional only when --probe-set names exactly one path")
            , ("probe-steps", "Frozen increasing JSON array of response steps, required when supplying probe logs")
            , ("probe-set", "JSON list of {path, steps, reference, candidate} probe attachments")
            ]
  where
    scored prefix =
        O.descriptions
            ( [ (prefix ++ "log", "Complete score of this side's path through the opposite implementation")
              , (prefix ++ "probe-steps", "Optional nonempty increasing JSON array of response steps from this score's declared full-vocabulary call")
              ]
                ++ executionIdentity prefix
            )
    probed prefix =
        O.descriptions ((prefix ++ "log", "Complete full-vocabulary score through this implementation on the selected probe path") : executionIdentity prefix)
    executionIdentity prefix =
        [ (prefix ++ "exit-code", "Independently recorded score process exit status")
        , (prefix ++ "call", "Actual score call identity")
        , (prefix ++ "attempt", "Actual score attempt identity")
        , (prefix ++ "instance", "Actual score activation instance")
        ]

inferenceRun :: String -> [OptDescr (String, String)]
inferenceRun prefix =
    InferenceInput.declarationWith prefix
        ++ O.descriptions
            [ (prefix ++ "log", "Complete standalone or finite-batch inference stdout")
            , (prefix ++ "exit-code", "Independently recorded process exit status")
            , (prefix ++ "calls", "Calls array given to invar infer batch, declaring the whole batch this run's log records; the run takes its member by binding")
            ]

usage :: String
usage = usageInfo "Usage: invar compare numerical OPTIONS\nCompare finite paired inference observations using declared calls and actual log snapshots.\nOptional reference-score-* and candidate-score-* inputs admit full-path cross-scores.\nDeclare each full-vocabulary score's own steps with its score-probe-steps option; omission declares a plain score.\nEach selected-path ratio is source minus opposite target on that source's path.\nKL requires --probe-path, or a --probe-set with exactly one path; reference-probe-* and candidate-probe-* bind full vectors at --probe-steps.\nScore attachments and KL probes are supplied independently; neither supplies the other implicitly.\nEvery selected-step KL upper bound must meet the budget; an unresolved interval is unknown.\nUse run argument arrays accept these paired-observation options without --relation or --budget.\nA successful command reports accept, refute or unknown; it does not grant use admission.\nModel substitution remains unknown." options
