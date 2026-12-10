{-# LANGUAGE OverloadedStrings #-}

module Invar.History.Artifacts (initial, successor) where

import Control.Monad (unless)
import Data.Aeson (Value, object, withObject, (.=))
import Data.Aeson.Types (parseEither)
import Data.Bifunctor qualified as Bifunctor
import Data.ByteString (ByteString)
import Data.ByteString qualified as Bytes
import Data.List (elemIndex)
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Maybe (listToMaybe)
import Data.Text (Text)
import Invar.History.Cohort qualified as Cohort
import Invar.History.Generation qualified as Generation
import Invar.History.Publication qualified as Publication
import Invar.History.Rescore qualified as Rescore
import Invar.Infer.Observation qualified as Inference
import Invar.Infer.Trajectory qualified as Trajectory
import Invar.Json qualified as Json
import Invar.Learn qualified as Learn
import Invar.Learn.Adapter qualified as Adapter
import Invar.Learn.Checkpoint qualified as Checkpoint
import Invar.Learn.Codec qualified as Codec
import Invar.Learn.Gradient qualified as Gradient
import Invar.Learn.Observation qualified as Observation
import Invar.Learn.Probability qualified as Probability
import Invar.Learn.State qualified as State
import Invar.Learn.Step qualified as Step
import Invar.Learn.Stream qualified as S
import Invar.Paths qualified as Paths
import Invar.Policy qualified as Policy
import Invar.Spec.Invocation qualified as V
import System.FilePath ((</>))
import System.Posix.Files qualified as Posix

initial :: Codec.Decoder -> (Learn.Settings, FilePath) -> IO (Map Text [Integer], Value, State.Initial)
initial decoder (settings, path) = do
    status <- Posix.getSymbolicLinkStatus path
    unless (Posix.isDirectory status) (invalid "Initial checkpoint is not a direct directory")
    observed <- Codec.withSession decoder $ \session -> State.observeInitial session (settings, path)
    summary <- stateSummary (State.initialChecked observed) (State.initialSteps observed)
    pure (State.initialSchema observed, object ["checkpoint" .= path, "policy" .= Learn.policy settings, "learner" .= Learn.learner settings, "tokenizer" .= Learn.tokenizer settings, "base" .= Learn.base settings, "assembly" .= Learn.assembly settings, "state" .= summary], observed)

successor :: (Codec.Decoder, Map Text [Integer]) -> (Integer, Generation.Generation) -> Publication.Observed -> ([String], [Rescore.Entry]) -> IO (Value, State.Observed, Gradient.Observed, Paths.UpdateObservations)
successor (decoder, schema) (expected, generation) published (names, entries) = do
    let path = Publication.directory published
        report = Cohort.update (Generation.cohort generation)
    parameters <- either invalid pure (Adapter.parameters schema)
    state' <- Codec.withSession decoder $ \session -> State.observe session (report, schema, path)
    let counted = State.steps state'
    unless (not (null counted) && all (== expected) counted) (invalid "AdamW steps differ from the optimizer steps of the committed updates")
    observed <- stateSummary (State.checked state') counted
    (gradients, gradient) <- Gradient.observe parameters (report, path </> "gradients.safetensors")
    probabilities <- Observation.probability report (path </> "probabilities.json")
    either invalid pure (reported generation probabilities)
    inference <- case Cohort.inferences (Generation.cohort generation) of
        first : _ -> pure first
        [] -> invalid "A generation has no admitted inference for its model identity"
    description <- either invalid pure (Inference.policyDescription inference)
    learnerSide <- either invalid pure (Generation.learner generation)
    currentStates <- either invalid pure (Generation.currents generation)
    let engineSide = Paths.Side (Policy.model description) (Policy.revision description) (Policy.tokenizer description) (Policy.base description) (Policy.assembly description)
    engineExecutions <- either invalid pure (executions probabilities (Cohort.inferences (Generation.cohort generation)))
    sampled <- either invalid pure (Paths.fromSamples learnerSide engineSide report probabilities engineExecutions currentStates)
    logs <- traverse (Bytes.readFile . Rescore.logPath) entries
    scores <- either invalid pure (traverse (rescore engineSide (names, probabilities, Cohort.inferences (Generation.cohort generation)) sampled) (zip entries logs))
    observations <- either invalid pure (Paths.rescored scores sampled)
    learnerGap <- either (invalid . show) pure (Paths.measureAll (Paths.proximal observations))
    referenceGap <- case Paths.references observations of
        [] -> pure Nothing
        pairs -> Just <$> either (invalid . show) pure (Paths.measureAll pairs)
    let diagnostics = ["reference_engine" .= Paths.describeGap value | Just value <- [referenceGap]]
    pure (object (["publication" .= Publication.describe published, "state" .= observed, "gradients" .= gradients, "probabilities" .= map Probability.sampleObject probabilities, "learner_engine" .= Paths.describeGap learnerGap] ++ diagnostics), state', gradient, observations)

rescore :: Paths.Side -> ([String], [Probability.Sample], [Inference.Report]) -> Paths.UpdateObservations -> (Rescore.Entry, ByteString) -> Either String Paths.Rescore
rescore engine (names, samples, reports) observations (entry, encoded) = do
    (sample, source) <- maybe (Left ("A rescore names a sample outside its generation: " ++ Rescore.sample entry)) Right (elemIndex (Rescore.sample entry) names >>= \position -> listToMaybe (drop position (zip samples reports)))
    let label = Probability.sampleName sample
    learner <- maybe (Left "A rescored sample has no proximal observation") Right (listToMaybe [observed | (observed, _) <- Paths.proximal observations, Paths.provenanceName observed == label])
    Bifunctor.first (("Rescore of generation " ++ show (Rescore.generation entry) ++ " sample " ++ Rescore.sample entry ++ ": ") ++) (Rescore.admit engine (Paths.adapter (Paths.forward learner)) source label entry encoded)

executions :: [Probability.Sample] -> [Inference.Report] -> Either String (Map Text Paths.Execution)
executions samples reports = do
    unless (length samples == length reports) (Left "A generation's path samples and admitted inferences differ")
    Map.fromList <$> traverse pair (zip samples reports)
  where
    pair (sample, inferenceReport) = do
        unless (Probability.behavior sample == Trajectory.behaviorBits (Inference.trajectory inferenceReport)) (Left "A path sample's behavior words differ from its admitted inference")
        pure (Probability.sampleName sample, execution inferenceReport)

execution :: Inference.Report -> Paths.Execution
execution report = case Inference.binding report of
    V.Binding (V.CallId call) (V.AttemptId attempt) (V.Instance instance') -> Paths.Execution call attempt instance' (Inference.logDigest report)

stateSummary :: Checkpoint.Checked -> [Integer] -> IO Value
stateSummary checked steps = pure (object ("steps" .= steps : Checkpoint.rngSummary checked))

reported :: Generation.Generation -> [Probability.Sample] -> Either String ()
reported generation probabilities = mapM_ check (Generation.stepOutputs generation)
  where
    expected = Map.fromList [(Probability.sampleName sample, sample) | sample <- probabilities]
    check encoded = do
        decoded <- Json.decode encoded >>= parseEither (withObject "learner step record" Step.decode)
        case decoded of
            Just (Step.Proximal name words32) -> matches name words32 (Just . Probability.proximal)
            Just (Step.Reference name words32) -> matches name words32 Probability.reference
            Just (Step.Current report) -> matches (S.sample report) (S.words32 report) (lookup (S.step report) . Probability.currents)
            _ -> Left "A logged learner record does not report step words"
    matches name words32 role = do
        observed <- maybe (Left "Unmatched learner step record") Right (Map.lookup name expected)
        unless (role observed == Just words32) (Left "Logged learner step words differ from the probability artifact")

invalid :: String -> IO value
invalid = ioError . userError
