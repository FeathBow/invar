{-# LANGUAGE OverloadedStrings #-}

module Invar.Use (
    Key (..),
    Input (..),
    Domain (..),
    Case (..),
    BoundRun (..),
    ObservationError (..),
    Scope,
    ScopeId,
    Observed,
    Unit (..),
    Metric (..),
    Claim (..),
    Confidence (..),
    Problem (..),
    Budget (..),
    Population (..),
    Standard (..),
    NumericalRequirement (..),
    InvarianceRequirement (..),
    Criterion (..),
    LossRequirement (..),
    Premise (..),
    Reliance (..),
    UseContract (..),
    Transfer (..),
    Decision (..),
    Admission,
    AdmissionProblem (..),
    ReliedOn (..),
    Finding,
    observe,
    withPaths,
    establish,
    finding,
    admit,
    validate,
    admissionContract,
    admissionScope,
    evidence,
    conditions,
    confidence,
    scope,
    scopeId,
    units,
    mean,
    measurements,
    numerical,
    describe,
    describeFinding,
    describeDecision,
    decodeContract,
    decodeRelation,
    describeContract,
    describeConfidence,
    bounds,
    lossClaims,
) where

import Control.Monad (unless)
import Data.Aeson (Value, object, (.=))
import Data.Foldable (toList)
import Data.List (find, nub)
import Data.List.NonEmpty (NonEmpty)
import Data.Ratio (denominator, numerator)
import Data.Text qualified as Text
import Invar.Artifact qualified as Artifact
import Invar.Evidence.Encoding qualified as EvidenceEncoding
import Invar.Numerical qualified as Numerical
import Invar.Paths qualified as Paths
import Invar.Spec.Domain (Domain (..), Input (..))
import Invar.Spec.Domain qualified as Domain
import Invar.Spec.Evidence qualified as Evidence
import Invar.Spec.Measurement qualified as Measurement
import Invar.Spec.Use (Claim (..), Confidence (..), Key (..), Metric (..), Observed, Problem (..), Scope, ScopeId, Unit (..), confidence, mean, measurements, scope, scopeId, units)
import Invar.Spec.Use qualified as U
import Invar.Use.Admission (Admission, AdmissionProblem (..), Decision (..), ReliedOn (..), admissionContract, admissionScope, admit, conditions, evidence, validate)
import Invar.Use.Contract (Budget (..), Criterion (..), InvarianceRequirement (..), LossRequirement (..), NumericalRequirement (..), Population (..), Premise (..), Reliance (..), Standard (..), Transfer (..), UseContract (..))
import Invar.Use.Contract qualified as Contract
import Invar.Use.Encoding (decodeContract, decodeRelation, describeContract)
import Invar.Use.Encoding qualified as Encoding
import Invar.Use.Finding (Finding (..), PolicyDifference (..), establish, finding, lossClaims, pathPolicyDifferences)
import Invar.Use.Observation (BoundRun (..), Case (..), ObservationError (..), observe)

withPaths :: [(U.Key, [Paths.Observed])] -> U.Observed -> Either String U.Observed
withPaths attachments observed = do
    let U.Observed selected unitValues _ = observed
        U.Scope _ domain _ samples = selected
        known = map U.key (toList samples)
        supplied = map fst attachments
        admitted = filter ((`elem` known) . fst) attachments
    unless (length (nub supplied) == length supplied) (Left "A training path observation names an input twice")
    case filter ((`notElem` known) . fst) attachments of
        (key, _) : _ -> Left ("A training path observation names an unknown input: " ++ show key)
        [] -> pure ()
    mapM_ (bound domain) attachments
    pure (U.Observed selected unitValues admitted)
  where
    bound domain (key, observations) = case find ((== key) . Domain.inputKey) (Domain.declaredInputs domain) of
        Nothing -> Left ("A training path observation names an unknown input: " ++ show key)
        Just selected -> mapM_ (check key selected) observations
    check key selected actual = mapM_ (matches key selected) [Paths.learner actual, Paths.engine actual]
    matches key selected observation =
        let declared = Paths.input observation
            same = Text.pack (Domain.prompt selected) == Paths.inputPrompt declared && Domain.tokens selected == Paths.inputLimit declared && Domain.temperature selected == Paths.inputTemperature declared && Domain.seed selected == Paths.inputSeed declared
         in unless same (Left ("A training path observation does not match input " ++ show key))

describeFinding :: Finding -> Value
describeFinding (Finding target _ result observed) =
    object
        ( [ "scope_sha256" .= Artifact.hex identity
          , "use_admission" .= ("not_evaluated" :: String)
          , "judgement" .= EvidenceEncoding.verdict witnessValue result
          ]
            ++ description
        )
  where
    U.ScopeId identity = scopeId (U.claimScope target)
    description =
        ("path_policy_differences" .= [object ["input" .= show key, "relation" .= show relation, "observation" .= Paths.describeObserved actual] | PolicyDifference key relation actual <- pathPolicyDifferences target observed]) : case target of
            Claim _ metric budget -> ["metric" .= show metric, "budget" .= rational budget, "strength" .= ("finite_domain" :: String)]
            PopulationClaim _ population metric budget -> ["metric" .= show metric, "budget" .= rational budget, "strength" .= ("population_hoeffding" :: String), "population" .= Encoding.standardValue (HoeffdingPopulation population)]
            EmpiricalBernsteinClaim _ population metric budget -> ["metric" .= show metric, "budget" .= rational budget, "strength" .= ("population_bernstein_mp2009" :: String), "population" .= Encoding.standardValue (EmpiricalBernsteinPopulation population)]
            Required _ selected -> ["requirements" .= Encoding.criterionValue selected]

witnessValue :: Evidence.Witness -> Value
witnessValue (Evidence.TaskLossWitness observed) = describe observed
witnessValue (Evidence.NumericalWitness observed) = Numerical.describe observed
witnessValue (Evidence.PathWitness observed) = Paths.describeObserved observed
witnessValue (Evidence.OutputWitness _ _) = object ["kind" .= ("output_bytes" :: String)]

describeDecision :: Decision -> Value
describeDecision (Undetermined reasons) = object ["status" .= ("unknown" :: String), "reasons" .= map show reasons]
describeDecision (Rejected counterexample) = object ["status" .= ("observed_violation" :: String), "finding" .= EvidenceEncoding.verdict witnessValue (Evidence.Refute counterexample)]
describeDecision (Admitted admitted) =
    object
        [ "status" .= ("admitted_under_declared_reliance" :: String)
        , "purpose" .= purpose (admissionContract admitted)
        , "scope_sha256" .= Artifact.hex identity
        , "requirements" .= Encoding.criterionValue (criterion (admissionContract admitted))
        , "methods" .= Evidence.methodNames (evidence admitted)
        , "remaining_conditions" .= map condition (conditions admitted)
        ]
  where
    U.ScopeId identity = scopeId (admissionScope admitted)
    condition (ReliedOn external selected) = object ["obligation" .= EvidenceEncoding.premise (Evidence.External external), "authority" .= Contract.authority selected, "basis_sha256" .= Artifact.hex (Contract.basis selected)]

bounds :: Finding -> [(Metric, Confidence)]
bounds = Evidence.bounds . finding

describeConfidence :: Confidence -> Value
describeConfidence bound = object ["units" .= unitCount bound, "alpha" .= rational (alpha bound), "width" .= rational (width bound), "upper" .= rational (upper bound)]

numerical :: Observed -> NonEmpty (Key, Numerical.Observed)
numerical observed = fmap (\sample -> (U.key sample, U.numerical sample)) samples
  where
    U.Scope _ _ _ samples = scope observed

describe :: Observed -> Value
describe observed =
    object
        [ "kind" .= ("finite-paired-observation/v1" :: String)
        , "scope" .= Artifact.hex identity
        , "domain" .= Encoding.domainValue document
        , "measurement" .= fmap Encoding.methodValue measured
        , "sample_count" .= length samples
        , "unit_count" .= length (units observed)
        , "weighting" .= ("equal declared units; equal members within each unit; repeated candidate executions add neither samples nor units" :: String)
        , "reference_loss" .= fmap rational (mean ReferenceLoss observed)
        , "candidate_loss" .= fmap rational (mean CandidateLoss observed)
        , "loss_increase" .= fmap rational (mean LossIncrease observed)
        , "units" .= fmap unitValue (units observed)
        , "samples" .= fmap sampleValue samples
        , "training_paths" .= [object ["cohort" .= cohort, "task" .= task, "observations" .= map Paths.describeObserved observations] | (U.Key cohort task, observations) <- attachments]
        , "unestablished" .= (["measurement meaning and parameter validity", "independent sampling", "schedule variation between repeated executions", "population guarantee", "use admission"] :: [String])
        ]
  where
    U.Scope (U.ScopeId identity) document measured samples = scope observed
    U.Observed _ _ attachments = observed

unitValue :: Unit -> Value
unitValue unit = object ["unit" .= unitName unit, "members" .= fmap keyValue (members unit), "reference_loss" .= fmap rational (referenceLoss unit), "candidate_loss" .= fmap rational (candidateLoss unit)]

sampleValue :: U.Sample -> Value
sampleValue sample = object ["key" .= keyValue (U.key sample), "unit" .= U.unitId sample, "reference_measurement" .= fmap measurementValue (U.reference sample), "candidate_measurement" .= fmap measurementValue (U.candidate sample), "numerical" .= Numerical.describe (U.numerical sample), "invariance" .= map Numerical.describe (U.invariance sample)]

measurementValue :: Measurement.Measurement -> Value
measurementValue measured = object ["raw" .= rational (Measurement.raw measured), "normalized_loss" .= rational (Measurement.value measured), "inputs" .= show (Measurement.inputs measured), "emission" .= show (Measurement.emission measured)]

keyValue :: Key -> Value
keyValue selected = object ["cohort" .= cohort selected, "task" .= task selected]

rational :: Rational -> Value
rational value = object ["numerator" .= numerator value, "denominator" .= denominator value]
