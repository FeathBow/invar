{-# LANGUAGE OverloadedStrings #-}

module UseAdmission (useAdmission, contractFor) where

import Calls (change, field, request, wire)
import Control.Monad (forM_)
import Data.Aeson (Value (..), eitherDecodeStrict, encode, object, toJSON, (.=))
import Data.Aeson.KeyMap qualified as KeyMap
import Data.ByteString qualified as Bytes
import Data.ByteString.Char8 qualified as Lines
import Data.ByteString.Lazy qualified as Lazy
import Data.Either (isLeft)
import Data.List (find)
import Data.List.NonEmpty qualified as NonEmpty
import Data.Ratio ((%))
import Data.Text qualified as Text
import Data.Word (Word32)
import GHC.Float (castFloatToWord32)
import Hedgehog
import Invar.Infer qualified as Infer
import Invar.Numerical qualified as N
import Invar.Paths qualified as P
import Invar.Policy qualified as Policy
import Invar.Spec.Evidence qualified as E
import Invar.Use qualified as U
import Invar.Use.Runs qualified as Runs
import Numeric.Natural (Natural)
import UseFixture qualified as F

useAdmission :: Group
useAdmission =
    Group
        "Explicit use admission"
        [ ("joint finite evidence retains its declared external reliance", once finite)
        , ("retained runs reject changed contract bytes before admission", once contractBinding)
        , ("a small difference cannot admit an inadequate reference", once inadequate)
        , ("missing numerical evidence stays unknown despite task success", once missingNumerical)
        , ("task success cannot override a numerical counterexample", once numericalViolation)
        , ("a single metric or finite evidence cannot fulfill another standard", once strength)
        , ("workload implementation and context must match the input contract", once domain)
        , ("uncovered external premises do not grant admission", once reliance)
        , ("invalid contracts and unsupported derivations stay explicit", once invalid)
        , ("Hoeffding uses 32 prompts rather than 128 seed outcomes", once statistical)
        , ("structured contracts preserve exact requirements and reject ambiguous inputs", once encoding)
        , ("repeated candidate executions certify only the declared invariance relation", once invariance)
        , ("a diverging repeat refutes invariance with that pair as the witness", once divergentRepeat)
        , ("invariance contracts need enough executions, exact relations and declared schedule variation", once invarianceContract)
        , ("a declared transfer carries evidence only under a relied-on preservation premise", once transfer)
        , ("a training path requirement is admitted within its per-token budget and violated outside it", once trainingPaths)
        ]
  where
    once = withTests 1 . property

contractFor :: U.BoundRun -> PropertyT IO U.UseContract
contractFor supplied = do
    implementation <- evalEither (Policy.describe ("test-model", "test-revision") (Infer.artifact request, Infer.tokenizer request, Infer.base request, Infer.assembly request))
    pure
        U.UseContract
            { U.purpose = "Finite test fixture mechanism only"
            , U.declaredDomain = U.domain supplied
            , U.declaredMeasurement = U.measurement supplied
            , U.referenceImplementation = implementation
            , U.candidateImplementation = implementation
            , U.learnerImplementation = Just implementation
            , U.maximumContext = 3
            , U.criterion =
                U.Criterion
                    [U.NumericalRequirement N.SameTermination [] "Fixture termination comparison"]
                    (Just (U.LossRequirement (U.Budget (1 % 2) "Exact fixture boundary") (U.Budget (1 % 6) "Exact fixture boundary") U.FiniteDomain))
                    []
            , U.freezeProtocol = "Fixture declaration only; not an actual sealed execution"
            , U.isolationProtocol = "Fixture-only access declaration"
            , U.selectionProtocol = "One declared fixture comparison"
            , U.reliance = [U.Reliance kind "Test-only named authority" (Bytes.replicate 32 7) | kind <- [minBound .. maxBound]]
            , U.transfers = []
            }

established :: U.UseContract -> U.Observed -> U.Finding
established contract observed = U.establish (U.Required (U.scope observed) (U.criterion contract)) observed

accepted :: U.Decision -> PropertyT IO U.Admission
accepted (U.Admitted result) = pure result
accepted other = annotateShow other >> failure

unknown :: U.Decision -> PropertyT IO [U.AdmissionProblem]
unknown (U.Undetermined reasons) = pure reasons
unknown other = annotateShow other >> failure

finite :: PropertyT IO ()
finite = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let result = U.admit contract (established contract observed)
    admitted <- accepted result
    U.admissionContract admitted === contract
    U.admissionScope admitted === U.scope observed
    length (U.conditions admitted) === 57
    length (E.assumptions (U.evidence admitted)) === 53
    field "status" (U.describeDecision result) === String "admitted_under_declared_reliance"
    assert (all ((== 32) . Bytes.length . U.basis . U.supporting) (U.conditions admitted))

inadequate :: PropertyT IO ()
inadequate = do
    supplied <- F.fixture [trial {F.before = "#### 99", F.after = "#### 99"} | trial <- F.trials]
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    U.mean U.LossIncrease observed === Just 0
    let result = U.admit contract (established contract observed)
    case result of
        U.Rejected counterexample -> do
            E.witness counterexample === E.TaskLossWitness observed
            field "witness" (field "finding" (U.describeDecision result)) === U.describe observed
        unexpected -> annotateShow unexpected >> failure

numericalViolation :: PropertyT IO ()
numericalViolation = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    changed <- case U.cases supplied of
        [] -> failure
        first : remaining -> do
            let pair = U.paired first
                candidate = N.candidate pair
            let (status, bytes) = F.logged candidate
            events <- evalEither (traverse eitherDecodeStrict (Lines.lines bytes))
            let alter event
                    | field "stage" event == String "result" = change "tokens" (toJSON [1, 2, 4 :: Int]) event
                    | otherwise = event
                modified = candidate {N.recorded = N.Standalone status (wire (map alter events))}
            pure supplied {U.cases = first {U.paired = pair {N.candidate = modified}} : remaining}
    observed <- evalEither (U.observe changed)
    let criterion = (U.criterion contract) {U.numericalRequirements = [U.NumericalRequirement N.SameTokens [] "Exact fixture comparison"]}
        requested = contract {U.criterion = criterion}
        result = U.admit requested (established requested observed)
    U.mean U.LossIncrease observed === Just (1 % 6)
    let recorded = U.candidateImplementation requested
    current <- evalEither (Policy.describe (Policy.model recorded, Policy.revision recorded) (Policy.adapter recorded, Policy.tokenizer recorded, Policy.base recorded, replicate 64 '1'))
    let carried = requested {U.referenceImplementation = current, U.candidateImplementation = current, U.transfers = [U.Transfer side recorded "Reviewed diff" | side <- [N.Reference, N.Candidate]]}
    forM_ [carried, carried {U.reliance = filter ((/= U.ImplementationPreservation) . U.premise) (U.reliance carried)}] $ \declared ->
        U.admit declared (established declared observed) === U.Undetermined [U.TransferredViolation]
    case result of
        U.Rejected counterexample -> case E.witness counterexample of
            E.NumericalWitness measured -> field "witness" (field "finding" (U.describeDecision result)) === N.describe measured
            unexpected -> annotateShow unexpected >> failure
        unexpected -> annotateShow unexpected >> failure

missingNumerical :: PropertyT IO ()
missingNumerical = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let criterion = (U.criterion contract) {U.numericalRequirements = [U.NumericalRequirement (N.FullVocabularyKLWithin N.Reference N.ReferenceToCandidate 1) [0] "Preselected fixture probe"]}
        requested = contract {U.criterion = criterion}
    reasons <- unknown (U.admit requested (established requested observed))
    reasons === [U.FindingUnknown (E.NumericalProblem N.MissingFullVocabulary)]

population :: U.Population
population = U.Population "Fixture population only" "Independent prompt draws are an explicit premise" "Four predeclared seeds per prompt" (1 % 40) (1 % 40) (1 % 20)

strength :: PropertyT IO ()
strength = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let finiteFinding = established contract observed
        populationContract = mapLoss (\requested -> requested {U.standard = U.HoeffdingPopulation population}) contract
    first <- unknown (U.admit contract (U.establish (U.Claim (U.scope observed) U.LossIncrease 1) observed))
    assert (U.RequirementsMismatch `elem` first)
    second <- unknown (U.admit populationContract finiteFinding)
    assert (U.RequirementsMismatch `elem` second)

domain :: PropertyT IO ()
domain = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    other <- F.fixture [trial {F.answer = "#### 99"} | trial <- F.trials]
    alteredPolicy <- evalEither (Policy.successor (replicate 64 'b') (U.candidateImplementation contract))
    forM_ [contract {U.declaredDomain = U.domain other}, contract {U.candidateImplementation = alteredPolicy}, contract {U.maximumContext = 2}] $ \changed -> do
        reasons <- unknown (U.admit changed (established contract observed))
        assert (not (null reasons))

reliance :: PropertyT IO ()
reliance = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    forM_ [U.ParameterMeaning, U.MeasurementMeaning, U.MeasurementInput, U.ExecutionAuthenticity, U.ContractFrozen, U.AcceptanceIsolation, U.RequirementsJustified, U.SelectionControl] $ \kind -> do
        let requested = contract {U.reliance = filter ((/= kind) . U.premise) (U.reliance contract)}
        reasons <- unknown (U.admit requested (established requested observed))
        assert (not (null reasons) && all missing reasons)
  where
    missing (U.MissingReliance _) = True
    missing _ = False

invalid :: PropertyT IO ()
invalid = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let invalidPopulation = population {U.familyAlpha = 1 % 100}
    forM_ [contract {U.purpose = " "}, contract {U.reliance = U.reliance contract ++ U.reliance contract}, mapLoss (\requested -> requested {U.standard = U.HoeffdingPopulation invalidPopulation}) contract] $ \changed -> do
        reasons <- unknown (U.admit changed (established changed observed))
        assert (any invalidReason reasons)
    let obligation = E.Obligation "unproved-state-preservation" "fixture/v1" "none" "domain" "binding"
        derived = mapLoss (\requested -> requested {U.standard = U.ConditionalDerivation [obligation]}) contract
    reasons <- unknown (U.admit derived (established derived observed))
    reasons === [U.FindingUnknown (E.TaskLossProblem (U.UnsupportedDerivation [obligation]))]
  where
    invalidReason (U.InvalidContract _) = True
    invalidReason _ = False

statistical :: PropertyT IO ()
statistical = do
    let values = [F.Trial (show question ++ "/" ++ show seed) ("question " ++ show question) seed "#### 12" "#### 12" "#### 12" False | question <- [1 .. 32 :: Int], seed <- [1 .. 4]]
    supplied <- F.fixture values
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let declared = population {U.referenceAlpha = 1 % 20, U.regressionAlpha = 1 % 20, U.familyAlpha = 1 % 10}
        target = U.PopulationClaim (U.scope observed) declared U.LossIncrease (1 % 50)
    case U.confidence target observed of
        Nothing -> failure
        Just bound -> do
            U.unitCount bound === 32
            U.alpha bound === 1 % 20
            assert (U.width bound > 432704 % 1000000 && U.width bound < 432705 % 1000000)
    case U.finding (U.establish target observed) of
        E.Unknown (E.TaskLossProblem (U.InsufficientLossBound U.LossIncrease budget bound)) -> do
            budget === 1 % 50
            U.unitCount bound === 32
        unexpected -> annotateShow unexpected >> failure
    let requested = mapLoss (\value -> value {U.referenceCeiling = U.Budget (1 % 4) "Fixture bound only", U.regressionCeiling = U.Budget (1 % 2) "Fixture bound only", U.standard = U.HoeffdingPopulation population}) contract
    admitted <- accepted (U.admit requested (established requested observed))
    [metric | E.HoeffdingBound metric _ <- E.methods (U.evidence admitted)] === [U.ReferenceLoss, U.LossIncrease]
    assert (any ((== U.IndependentUnits) . U.premise . U.supporting) (U.conditions admitted))

encoding :: PropertyT IO ()
encoding = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    let relations =
            [N.SameTokens, N.SameBehaviorBits, N.SameTermination, N.PrefixLogRatioWithin (1 % 7), N.PathLogRatioWithin (1 % 9), N.ModelSubstitution]
                ++ [N.ScoredPath side relation | side <- [N.Reference, N.Candidate], relation <- [P.SameWords, P.PerTokenLogGapWithin (1 % 19), P.PathLogRatioWithin (1 % 11)]]
                ++ [N.FullVocabularyKLWithin side direction (1 % 13) | side <- [N.Reference, N.Candidate], direction <- [N.ReferenceToCandidate, N.CandidateToReference]]
                ++ [N.SamePathWords side | side <- [N.Reference, N.Candidate]]
                ++ [N.PerTokenLogGapWithin side (1 % 15) | side <- [N.Reference, N.Candidate]]
                ++ [N.TrainingPathLogRatioWithin side (1 % 17) | side <- [N.Reference, N.Candidate]]
        criterion = (U.criterion contract) {U.numericalRequirements = U.NumericalRequirement N.SameTermination [] "Fixture" : [U.NumericalRequirement relation [0, 4] "Codec fixture only" | relation <- relations], U.invarianceRequirements = [U.InvarianceRequirement relation 3 "Codec fixture only" | relation <- [N.SameBehaviorBits, N.SameTokens, N.SameTermination]]}
        obligation = E.Obligation "unproved" (Bytes.pack [0, 255]) "observation" "domain" "binding"
        standards = [U.FiniteDomain, U.HoeffdingPopulation population, U.EmpiricalBernsteinPopulation population, U.ConditionalDerivation [obligation]]
        bytes = Lazy.toStrict . encode
        decode = U.decodeContract
    forM_ standards $ \standard -> do
        let selected = mapLoss (\value -> value {U.standard = standard}) contract {U.criterion = criterion}
        decode (bytes (U.describeContract selected)) === Right selected
    let original = U.describeContract contract
        invalidDenominator = object ["limit" .= object ["numerator" .= (1 :: Int), "denominator" .= (0 :: Int)], "rationale" .= String "invalid fixture"]
        malformed =
            [ change "unexpected" Null original
            , change "format" (String "unknown") original
            , change "domain" Null original
            , change "measurement" (change "program_hex" (String "invalid hex") (field "measurement" original)) original
            , change "criterion" (change "loss" (change "reference_ceiling" invalidDenominator (field "loss" (field "criterion" original))) (field "criterion" original)) original
            ]
    forM_ malformed $ \value -> assert (isLeft (decode (bytes value)))
    assert (isLeft (decode ("{\"format\":\"invar-use-contract\"," <> Bytes.drop 1 (bytes original))))
    assert (isLeft (decode (bytes (change "format" (String "invar-use-contract-v1") original))))

withInvariance :: N.Relation -> Natural -> U.UseContract -> U.UseContract
withInvariance relation count contract = contract {U.criterion = (U.criterion contract) {U.invarianceRequirements = [U.InvarianceRequirement relation count "Fixture invariance only"]}}

alterRepeat :: Int -> String -> (Value -> Value) -> U.BoundRun -> PropertyT IO U.BoundRun
alterRepeat position stage alter supplied = case U.cases supplied of
    [] -> failure
    first : remaining -> do
        modified <- traverse (\(index, run) -> if index == position then alterStage stage alter run else pure run) (zip [0 ..] (U.repeats first))
        pure supplied {U.cases = first {U.repeats = modified} : remaining}

alterStage :: String -> (Value -> Value) -> N.Run -> PropertyT IO N.Run
alterStage stage alter run = do
    let (status, bytes) = F.logged run
    events <- evalEither (traverse eitherDecodeStrict (Lines.lines bytes))
    let update event
            | field "stage" event == String (Text.pack stage) = alter event
            | otherwise = event
    pure run {N.recorded = N.Standalone status (wire (map update events))}

invariance :: PropertyT IO ()
invariance = do
    supplied <- F.repeated 2 F.trials
    contract <- withInvariance N.SameBehaviorBits 3 <$> contractFor supplied
    observed <- evalEither (U.observe supplied)
    length (U.units observed) === 2
    length (U.numerical observed) === 4
    U.mean U.LossIncrease observed === Just (1 % 6)
    admitted <- accepted (U.admit contract (established contract observed))
    case E.conclusion (U.evidence admitted) of
        E.All conjuncts -> length conjuncts === 2 + 4 + 4 * 2
        unexpected -> annotateShow unexpected >> failure
    length (E.assumptions (U.evidence admitted)) === 53 + 8 * 6
    length (U.conditions admitted) === 57 + 8 * 6 + 8
    length [() | U.ReliedOn _ selected <- U.conditions admitted, U.premise selected == U.ScheduleVariation] === 8
    field "unit_count" (U.describe observed) === Number 2
    field "sample_count" (U.describe observed) === Number 4

divergentRepeat :: PropertyT IO ()
divergentRepeat = do
    supplied <- F.repeated 2 F.trials
    contract <- withInvariance N.SameBehaviorBits 3 <$> contractFor supplied
    changed <- alterRepeat 1 "result" (change "behavior" (toJSON [-0.75, -0.25 :: Double]) . change "behavior_bits" (toJSON [0xbf400000, 0xbe800000 :: Word32])) supplied
    observed <- evalEither (U.observe changed)
    let tokens = withInvariance N.SameTokens 3 contract
    _ <- accepted (U.admit tokens (established tokens observed))
    case U.admit contract (established contract observed) of
        U.Rejected counterexample -> case E.witness counterexample of
            E.NumericalWitness measured -> do
                field "tokens_equal" (N.describe measured) === Bool True
                field "behavior_bits_equal" (N.describe measured) === Bool False
                assert (N.scopeId (N.scope measured) `notElem` map (N.scopeId . N.scope . snd) (NonEmpty.toList (U.numerical observed)))
            unexpected -> annotateShow unexpected >> failure
        unexpected -> annotateShow unexpected >> failure

contractBinding :: PropertyT IO ()
contractBinding = do
    supplied <- F.repeated 1 F.trials
    original <- contractFor supplied
    let contract = withInvariance N.SameBehaviorBits 2 original
        bytes = Lazy.toStrict . encode
        prepared = bytes . U.describeContract
        entries = [Runs.Entry (U.Key 0 "a1") [] [[]]]
        recorded = bytes (Runs.encode (prepared contract) entries)
        withBudget limit = contract {U.criterion = (U.criterion contract) {U.numericalRequirements = [U.NumericalRequirement (N.FullVocabularyKLWithin N.Reference N.ReferenceToCandidate limit) [0] "Fixed probe"]}}
    decoded <- evalEither (U.decodeContract (prepared contract))
    prepared decoded === prepared contract
    Runs.decode (prepared decoded) recorded === Right entries
    observed <- evalEither (U.observe supplied)
    _ <- accepted (U.admit decoded (established decoded observed))
    assert (isLeft (Runs.decode (prepared original) recorded))
    assert (isLeft (Runs.decode (prepared contract <> "\n") recorded))
    let strict = bytes (Runs.encode (prepared (withBudget (1 % 100))) entries)
    assert (isLeft (Runs.decode (prepared (withBudget (1 % 10))) strict))

invarianceContract :: PropertyT IO ()
invarianceContract = do
    supplied <- F.repeated 1 F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let three = withInvariance N.SameBehaviorBits 3 contract
    reasons <- unknown (U.admit three (established three observed))
    reasons === [U.InsufficientExecutions (U.Key 0 name) 3 2 | name <- ["a1", "a2", "a3", "b1"]]
    let two = withInvariance N.SameBehaviorBits 2 contract
    _ <- accepted (U.admit two (established two observed))
    forM_ [U.InvarianceRequirement N.SameBehaviorBits 1 "Fixture", U.InvarianceRequirement (N.PrefixLogRatioWithin 1) 2 "Fixture", U.InvarianceRequirement N.SameTokens 2 " "] $ \requirement -> do
        let changed = contract {U.criterion = (U.criterion contract) {U.invarianceRequirements = [requirement]}}
        problems <- unknown (U.admit changed (established changed observed))
        assert (any invalidReason problems)
    let uncovered = two {U.reliance = filter ((/= U.ScheduleVariation) . U.premise) (U.reliance contract)}
    missing <- unknown (U.admit uncovered (established uncovered observed))
    assert (not (null missing) && all unsupported missing)
    differing <- alterRepeat 0 "loaded_adapter" (change "revision" (String "other-model-revision")) supplied
    case U.observe differing of
        Left (U.MixedImplementation N.Candidate _) -> success
        unexpected -> annotateShow unexpected >> failure
    case U.cases supplied of
        [] -> failure
        first : remaining -> case U.observe supplied {U.cases = first {U.repeats = [N.candidate (U.paired first)]} : remaining} of
            Left (U.ReusedExecution N.Candidate _) -> success
            unexpected -> annotateShow unexpected >> failure
  where
    invalidReason (U.InvalidContract _) = True
    invalidReason _ = False
    unsupported (U.MissingReliance _) = True
    unsupported _ = False

mapLoss :: (U.LossRequirement -> U.LossRequirement) -> U.UseContract -> U.UseContract
mapLoss transform contract = contract {U.criterion = selected {U.lossRequirement = transform <$> U.lossRequirement selected}}
  where
    selected = U.criterion contract

transfer :: PropertyT IO ()
transfer = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    observed <- evalEither (U.observe supplied)
    let recorded = U.candidateImplementation contract
        described (adapter, assembly) = Policy.describe (Policy.model recorded, Policy.revision recorded) (adapter, Policy.tokenizer recorded, Policy.base recorded, assembly)
    current <- evalEither (described (Policy.adapter recorded, replicate 64 '1'))
    other <- evalEither (described (Policy.adapter recorded, replicate 64 '2'))
    reweighted <- evalEither (described (replicate 64 'b', replicate 64 '1'))
    assert (Policy.assembly recorded `notElem` [Policy.assembly current, Policy.assembly other])
    let moved = contract {U.referenceImplementation = current, U.candidateImplementation = current}
        carried = moved {U.transfers = [U.Transfer side recorded "Reviewed diff changes no numerical dependency" | side <- [N.Reference, N.Candidate]]}
        admitting requested = U.admit requested (established requested observed)
    mismatched <- unknown (admitting moved)
    assert (not (null mismatched) && all isMismatch mismatched)
    admitted <- accepted (admitting carried)
    let relied = [U.premise (U.supporting condition) | condition <- U.conditions admitted]
    length (filter (== U.ImplementationPreservation) relied) === 2
    let preserved result = [E.binding obligation | condition <- U.conditions result, let obligation = U.obligation condition, U.premise (U.supporting condition) == U.ImplementationPreservation]
        narrower = carried {U.criterion = (U.criterion carried) {U.numericalRequirements = []}}
    otherAdmission <- accepted (admitting narrower)
    assert (all (`notElem` preserved otherAdmission) (preserved admitted))

    length (U.conditions admitted) === 59
    U.admissionScope admitted === U.scope observed
    uncovered <- unknown (admitting carried {U.reliance = filter ((/= U.ImplementationPreservation) . U.premise) (U.reliance carried)})
    assert (not (null uncovered) && all isMissing uncovered)
    forM_
        [ carried {U.transfers = [U.Transfer N.Candidate current "Identical"]}
        , carried {U.transfers = [U.Transfer N.Candidate recorded " "]}
        , carried {U.referenceImplementation = reweighted, U.candidateImplementation = reweighted}
        , carried {U.transfers = U.transfers carried ++ U.transfers carried}
        ]
        $ \changed -> do
            reasons <- unknown (admitting changed)
            assert (any isInvalid reasons)
    unrelated <- unknown (admitting moved {U.transfers = [U.Transfer side other "Reviewed diff" | side <- [N.Reference, N.Candidate]]})
    assert (any isMismatch unrelated)
    oneSided <- unknown (admitting moved {U.transfers = [U.Transfer N.Candidate recorded "Reviewed diff"]})
    assert (U.ImplementationMismatch N.Reference (fst (NonEmpty.head (U.numerical observed))) `elem` oneSided)
    other' <- F.fixture [trial {F.answer = "#### 99"} | trial <- F.trials]
    widened <- unknown (U.admit carried {U.declaredDomain = U.domain other'} (established carried observed))
    assert (U.DomainMismatch `elem` widened)
    U.decodeContract (Lazy.toStrict (encode (U.describeContract carried))) === Right carried
    let original = U.describeContract contract
        previous = change "format" (String "invar-use-contract") (Object (KeyMap.delete "transfers" (object' original)))
    U.decodeContract (Lazy.toStrict (encode previous)) === Right contract
    assert (isLeft (U.decodeContract (Lazy.toStrict (encode (change "format" (String "invar-use-contract") original)))))
  where
    isMismatch (U.ImplementationMismatch _ _) = True
    isMismatch _ = False
    isMissing (U.MissingReliance _) = True
    isMissing _ = False
    isInvalid (U.InvalidContract _) = True
    isInvalid _ = False
    object' (Object fields) = fields
    object' _ = KeyMap.empty

trainingPaths :: PropertyT IO ()
trainingPaths = do
    supplied <- F.fixture F.trials
    contract <- contractFor supplied
    baseObserved <- evalEither (U.observe supplied)
    let names = ["a1", "a2", "a3", "b1"]
        policy = U.candidateImplementation contract
        forward = P.ForwardWeights (replicate 64 '1') (replicate 64 '2')
        tokenPath = P.pathId (P.TokenPath [10] [20, 21])
        rule = P.Rule 0.8 "processed" "none"
        inputs = U.declaredInputs (U.declaredDomain contract)
        inputFor name = case find ((== U.Key 0 name) . U.inputKey) inputs of
            Just selected -> P.Input (Text.pack (U.prompt selected)) (U.seed selected) (U.tokens selected) (U.temperature selected)
            Nothing -> error "Fixture input missing"
        learner name = P.Observation tokenPath rule (inputFor name) forward (P.ImplementationId "learner") (Just policy) (map castFloatToWord32 [-1, -2]) (P.Execution 1 2 3 (replicate 64 '9')) (P.Learner 0 0 (Text.pack name) P.Proximal)
        engine name = P.Observation tokenPath rule (inputFor name) forward (P.ImplementationId "engine") (Just policy) (map castFloatToWord32 [-1, -1.5]) (P.Execution 4 5 6 (replicate 64 '8')) (P.Rollout 0 (Text.pack name))
        scoped name = P.scoped (learner name) (engine name)
        current name = ((learner name) {P.provenance = P.Learner 0 1 (Text.pack name) P.Current}, engine name)
        changedEngine name = (engine name) {P.forward = P.ForwardWeights (replicate 64 '9') (replicate 64 '2')}
        otherScoped name = P.scoped (learner name) (changedEngine name)
    observed <- evalEither (U.withPaths [(U.Key 0 "a1", [scoped "a1"]), (U.Key 0 "a2", [scoped "a2", uncurry P.scoped (current "a2")]), (U.Key 0 "a3", [scoped "a3"]), (U.Key 0 "b1", [scoped "b1"])] baseObserved)
    let within = contract {U.criterion = (U.criterion contract) {U.numericalRequirements = U.NumericalRequirement (N.PerTokenLogGapWithin N.Candidate (1 % 2)) [] "Training path only" : U.numericalRequirements (U.criterion contract)}}
    admitted <- accepted (U.admit within (established within observed))
    assert (E.PathObservation `elem` E.methods (U.evidence admitted))
    let outside = within {U.criterion = (U.criterion within) {U.numericalRequirements = U.NumericalRequirement (N.PerTokenLogGapWithin N.Candidate (1 % 4)) [] "Training path only" : drop 1 (U.numericalRequirements (U.criterion within))}}
    case U.admit outside (established outside observed) of
        U.Rejected _ -> success
        unexpected -> annotateShow unexpected >> failure
    allOther <- evalEither (U.withPaths [(U.Key 0 name, [otherScoped name]) | name <- names] baseObserved)
    reasons <- unknown (U.admit within (established within allOther))
    assert (not (null reasons) && all isFindingUnknown reasons)
    mixed <- evalEither (U.withPaths ((U.Key 0 "a1", [otherScoped "a1"]) : [(U.Key 0 name, [scoped name]) | name <- drop 1 names]) baseObserved)
    _ <- accepted (U.admit within (established within mixed))
    case U.describeFinding (established within mixed) of
        Object fields -> case KeyMap.lookup "path_policy_differences" fields of
            Just (Array values) -> assert (not (null values))
            _ -> failure
        _ -> failure
    missing <- unknown (U.admit within (established within baseObserved))
    assert (not (null missing) && all isFindingUnknown missing)
    partial <- evalEither (U.withPaths [(U.Key 0 "a1", [scoped "a1"])] baseObserved)
    partialMissing <- unknown (U.admit within (established within partial))
    assert (not (null partialMissing) && all isFindingUnknown partialMissing)
    partialOutside <- unknown (U.admit outside (established outside partial))
    assert (not (null partialOutside) && all isFindingUnknown partialOutside)
    reweighted <- evalEither (Policy.describe (Policy.model policy, Policy.revision policy) (replicate 64 '8', Policy.tokenizer policy, Policy.base policy, Policy.assembly policy))
    let weighted name = (learner name) {P.implementationPolicy = Just reweighted}
        weightedEngine name = (engine name) {P.implementationPolicy = Just reweighted}
    weightedObserved <- evalEither (U.withPaths [(U.Key 0 name, [P.scoped (weighted name) (weightedEngine name)]) | name <- names] baseObserved)
    _ <- accepted (U.admit within (established within weightedObserved))
    differentAssembly <- evalEither (Policy.describe (Policy.model policy, Policy.revision policy) (Policy.adapter policy, Policy.tokenizer policy, Policy.base policy, replicate 64 '7'))
    let altered name = (learner name) {P.implementationPolicy = Just differentAssembly}
        alteredEngine name = (engine name) {P.implementationPolicy = Just differentAssembly}
    alteredObserved <- evalEither (U.withPaths [(U.Key 0 name, [P.scoped (altered name) (alteredEngine name)]) | name <- names] baseObserved)
    case U.admit within (established within alteredObserved) of
        U.Undetermined problems -> assert (any isImplementationMismatch problems)
        unexpected -> annotateShow unexpected >> failure
    foreignObserved <- evalEither (U.withPaths ((U.Key 0 "a1", [P.scoped (altered "a1") (changedEngine "a1")]) : [(U.Key 0 name, [scoped name]) | name <- drop 1 names]) baseObserved)
    case U.admit within (established within foreignObserved) of
        U.Undetermined problems -> assert (any isImplementationMismatch problems)
        unexpected -> annotateShow unexpected >> failure
    let noLearner = within {U.learnerImplementation = Nothing}
    case U.admit noLearner (established noLearner observed) of
        U.Undetermined problems -> assert (U.InvalidContract "path requirements need a learner implementation" `elem` problems)
        unexpected -> annotateShow unexpected >> failure
    assert (isLeft (U.withPaths [(U.Key 0 "a1", [scoped "a1"]), (U.Key 0 "a1", [])] baseObserved))
    let badInput name = (learner name) {P.input = P.Input "wrong prompt" 1 1 0.8}
    assert (isLeft (U.withPaths [(U.Key 0 "a1", [P.scoped (badInput "a1") (engine "a1")])] baseObserved))
    let negative = within {U.criterion = (U.criterion within) {U.numericalRequirements = U.NumericalRequirement (N.PerTokenLogGapWithin N.Candidate (-1)) [] "Training path only" : drop 1 (U.numericalRequirements (U.criterion within))}}
    case U.admit negative (established negative observed) of
        U.Undetermined problems -> assert (U.InvalidContract "negative path budget" `elem` problems)
        unexpected -> annotateShow unexpected >> failure
    forM_ [P.PerTokenLogGapWithin (-1), P.PathLogRatioWithin (-1)] $ \relation -> do
        let negativeScored = within {U.criterion = (U.criterion within) {U.numericalRequirements = [U.NumericalRequirement (N.ScoredPath N.Candidate relation) [] "Scored path only"]}}
        case U.admit negativeScored (established negativeScored observed) of
            U.Undetermined problems -> assert (U.InvalidContract "negative path budget" `elem` problems)
            unexpected -> annotateShow unexpected >> failure
    let negativeProbe = within {U.criterion = (U.criterion within) {U.numericalRequirements = [U.NumericalRequirement (N.FullVocabularyKLWithin N.Candidate N.ReferenceToCandidate (-1)) [0] "Probe only"]}}
    case U.admit negativeProbe (established negativeProbe observed) of
        U.Undetermined problems -> assert (U.InvalidContract "negative path budget" `elem` problems)
        unexpected -> annotateShow unexpected >> failure
    assert (isLeft (U.withPaths [(U.Key 9 "unknown", [])] baseObserved))

isImplementationMismatch :: U.AdmissionProblem -> Bool
isImplementationMismatch (U.ImplementationMismatch _ _) = True
isImplementationMismatch _ = False

isFindingUnknown :: U.AdmissionProblem -> Bool
isFindingUnknown (U.FindingUnknown _) = True
isFindingUnknown _ = False
