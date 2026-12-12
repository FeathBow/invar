{-# LANGUAGE LambdaCase #-}
{-# LANGUAGE OverloadedStrings #-}

module UsePrepare (run) where

import Check (Check, andThen, problem, value)
import Check qualified
import Control.Monad (unless, when)
import Crypto.Hash.SHA256 qualified as SHA256
import Data.Aeson (Value (..), eitherDecodeStrict, encode, object, (.=))
import Data.Aeson.Key qualified as Key
import Data.Aeson.KeyMap qualified as Fields
import Data.ByteString qualified as Bytes
import Data.ByteString.Lazy qualified as Lazy
import Data.Char (toLower)
import Data.Foldable (toList)
import Data.List (intercalate, isSuffixOf, nub)
import Data.Map.Strict qualified as Map
import Data.Ratio (denominator, numerator)
import Data.Text qualified as Text
import Envelope (Problem (..), command, refuse, succeed)
import Envelope qualified
import Invar.Artifact qualified as Artifact
import Invar.Cohort qualified as Cohort
import Invar.Policy qualified as Policy
import Invar.Spec.Program qualified as Program
import Invar.Use qualified as U
import Invar.Use.Decimal qualified as Decimal
import Invar.Use.Inputs qualified as Inputs
import Invar.Use.Measurement qualified as Measurement
import Invar.Use.Prepare qualified as Prepare
import Invar.Workload qualified as Workload
import Located qualified as L
import Options qualified as O
import System.Console.GetOpt (OptDescr)
import System.Directory (doesFileExist)
import System.FilePath (takeDirectory, (</>))
import UseExecution qualified as Execution
import UseInput (readDeclared)

format :: String
format = "invar-use-prepared-v1"

data Reliance = Reliance {premise :: String, authority :: String, basis :: [FilePath]}

data Scoring = ExactDecimal | Declared FilePath (Bytes.ByteString -> Measurement.MethodSpec) | Unmeasured

data Declaration = Declaration
    { scoring :: Scoring
    , workload :: FilePath
    , referencePolicy :: FilePath
    , candidatePolicy :: FilePath
    , learnerPolicy :: Maybe FilePath
    , purpose :: String
    , context :: Integer
    , criterion :: Value
    , protocols :: (String, String, String)
    , reliance :: [Reliance]
    , review :: [(String, String)]
    }

run :: [String] -> IO ()
run = command format "Usage: invar use prepare --declaration FILE --execution FILE --output FILE\nBuild a use contract from the owner's declaration and the execution plan. Prints one JSON document; read status and problems." options prepare

prepare :: [String] -> IO ()
prepare supplied = do
    fields <- either (\found -> refuse format [Problem "missing-argument" "argv" found]) pure (O.parse options supplied)
    declarationPath <- required fields "declaration"
    executionPath <- required fields "execution"
    output <- required fields "output"
    Envelope.output format "a contract" output
    (declarationValue, declarationBytes) <- readDeclared format "declaration" declarationPath
    (executionValue, executionBytes) <- readDeclared format "execution" executionPath
    decimal <- either (\found -> refuse format [Problem "internal-error" "artifact:measurement" (show found)]) pure Decimal.method
    (declared, plan) <- either (\found -> refuse format (found ++ uncovered decimal declarationValue)) pure (Check.run ((,) <$> declaration declarationValue <*> Execution.decode executionValue))
    let base = takeDirectory declarationPath
    (method, domain) <- case scoring declared of
        ExactDecimal -> (,) (Just decimal) <$> readWorkload True (base </> workload declared)
        Declared path specified -> (,) . Just <$> readMethod (base </> path) specified <*> readWorkload False (base </> workload declared)
        Unmeasured -> (,) Nothing <$> readWorkload False (base </> workload declared)
    reference <- readPolicy "reference_policy" (base </> referencePolicy declared)
    candidate <- readPolicy "candidate_policy" (base </> candidatePolicy declared)
    learner <- traverse (readPolicy "learner_policy" . (base </>)) (learnerPolicy declared)
    reliedOn <- traverse (digestBasis base) (zip [0 ..] (reliance declared))
    let (freeze, isolation, selection) = protocols declared
        skeleton = U.UseContract (purpose declared) domain method reference candidate learner (fromInteger (context declared)) (U.Criterion [] Nothing []) freeze isolation selection [] []
        document = case U.describeContract skeleton of
            Object encoded -> Object (Fields.insert "criterion" (criterion declared) (Fields.insert "reliance" (toJSONList reliedOn) encoded))
            other -> other
        contractBytes = Lazy.toStrict (encode document)
    contract <- either (\found -> refuse format [Problem "invalid-value" "declaration:decisions" ("The declared decisions do not form a valid contract: " ++ found)]) pure (U.decodeContract contractBytes)
    let invalid = [Problem "invalid-value" "declaration:decisions" (show reason) | U.InvalidContract reason <- U.validate contract]
        collection = case Check.run (Execution.collectionCheck contract plan) of
            Left problems -> problems
            Right () -> []
        expected = Prepare.expectedPremises contract
        declaredPremises = map fst reliedOn
        missing = [Problem "missing-reliance" "declaration:decisions.reliance" ("No reliance is declared for " ++ show kind ++ ", which this contract and execution plan raise") | kind <- expected, show kind `notElem` declaredPremises]
        report = Prepare.units contract
        scheduled = Execution.schedules (Prepare.inputCount report) (Prepare.candidateExecutions report) plan
    unless (null invalid && null collection && null missing) (refuse format (invalid ++ collection ++ missing))
    either (refuse format) pure (Check.run scheduled)
    Bytes.writeFile output contractBytes
    succeed
        format
        "prepared"
        "The contract is fully constructed and every required decision and reliance is present."
        "That any premise is true, that the candidate is good, or that a run will succeed."
        [ "contract" .= output
        , "contract_sha256" .= digest contractBytes
        , "declaration_sha256" .= digest declarationBytes
        , "execution_sha256" .= digest executionBytes
        , "units"
            .= object
                [ "inputs" .= Prepare.inputCount report
                , "units" .= Prepare.unitCount report
                , "seeds_per_unit" .= [object ["seeds" .= seeds, "units" .= count] | (seeds, count) <- Prepare.seedsPerUnit report]
                , "candidate_executions" .= Prepare.candidateExecutions report
                , "note" .= ("Repeated executions do not add units." :: String)
                ]
        , "expected_premises" .= object ["execution_sha256" .= digest executionBytes, "kinds" .= map show expected]
        , "owner_review" .= [object ["at" .= at, "reads_as" .= text] | (at, text) <- review declared]
        ]
  where
    required fields name = maybe (refuse format [Problem "missing-argument" ("argv:--" ++ name) ("--" ++ name ++ " is required")]) pure (O.optional fields name)
    digest = Artifact.hex . SHA256.hash
    toJSONList values = toJSON' [object ["premise" .= kind, "authority" .= who, "basis_sha256" .= identity] | (kind, (who, identity)) <- values]
    toJSON' = Array . foldr (\entry rest -> pure entry <> rest) mempty

uncovered :: Measurement.Method -> Value -> [Problem]
uncovered decimal document =
    [ Problem "missing-reliance" "declaration:decisions.reliance" ("No reliance is declared for " ++ show kind ++ ", which this contract and execution plan raise")
    | kind <- Prepare.premisesFor (Prepare.Shape (measured <* quality) (quality >>= standard) (nonempty "numerical") (nonempty "invariance") pathsDeclared scoredDeclared probedDeclared)
    , show kind `notElem` declared
    ]
  where
    at = foldl (\found name -> found >>= \case Object fields -> Fields.lookup (Key.fromString name) fields; _ -> Nothing) (Just document)
    measured = case at ["decisions", "scoring", "method"] of
        Just (String "exact-decimal") -> Just (Map.elems (Measurement.bindings (Measurement.specification decimal)))
        Just (String "declared") -> Just (maybe [] (either (const []) (map snd) . Check.run . bindings (L.root "declaration")) (at ["decisions", "scoring", "bindings"]))
        _ -> Nothing
    quality = case at ["decisions", "quality"] of Just (Object fields) -> Just fields; _ -> Nothing
    standard fields = case Fields.lookup "standard" fields of
        Just (Object chosen) -> case Fields.lookup "kind" chosen of
            Just (String "finite_domain") -> Just Prepare.Finite
            Just (String "population_hoeffding") -> Just Prepare.Hoeffding
            Just (String "population_bernstein_mp2009") -> Just Prepare.Bernstein
            _ -> Nothing
        _ -> Nothing
    nonempty name = case at ["decisions", "requirements", name] of
        Just (Array values) -> not (null values)
        _ -> False
    pathsDeclared = anyRelation (Text.isPrefixOf "training-path-")
    scoredDeclared = anyRelation (\kind -> any (`Text.isPrefixOf` kind) ["reference-path-", "candidate-path-"])
    probedDeclared = anyRelation (== "full-vocabulary-kl")
    anyRelation selected = case at ["decisions", "requirements", "numerical"] of
        Just (Array values) -> any (relationKind selected) values
        _ -> False
    relationKind selected (Object fields) = case Fields.lookup "relation" fields of
        Just (Object relation) -> case Fields.lookup "kind" relation of
            Just (String kind) -> selected kind
            _ -> False
        _ -> False
    relationKind _ _ = False
    declared = case at ["decisions", "reliance"] of
        Just (Array entries) -> [Text.unpack premise | Object entry <- toList entries, Just (String premise) <- [Fields.lookup "premise" entry]]
        _ -> []

bindings :: L.Path -> Value -> Check [(Program.Source, Measurement.Binding)]
bindings path found =
    L.list path found `andThen` \values ->
        traverse (\(index, entry) -> binding (L.item path index) entry) (zip [0 ..] values) `andThen` \bound ->
            if length (nub (map fst bound)) == length bound then value bound else problem "invalid-value" (L.render path) "Each program source is bound once"
  where
    binding entryPath entry =
        L.object entryPath entry `andThen` \fields ->
            L.only entryPath ["kind", "source", "field"] fields
                *> ( (\kind name observed -> (kind name, Measurement.ObservedField observed))
                        <$> (named fields entryPath "kind" `andThen` source (L.child entryPath "kind"))
                        <*> named fields entryPath "source"
                        <*> (named fields entryPath "field" `andThen` field (L.child entryPath "field"))
                   )
    named fields parent name = L.field "missing-decision" parent fields name `andThen` L.text "missing-decision" (L.child parent name)
    source at kind = case kind of
        "semantic" -> value Program.Semantic
        "operational" -> value Program.Operational
        "logical_random" -> value Program.LogicalRandom
        _ -> problem "invalid-value" (L.render at) "Expected semantic, operational or logical_random"
    field at name = case [chosen | chosen <- [minBound .. maxBound :: Measurement.Field], show chosen == name] of
        [chosen] -> value chosen
        _ -> problem "invalid-value" (L.render at) ("Expected an observed field: " ++ intercalate ", " (map show [minBound .. maxBound :: Measurement.Field]))

readWorkload :: Bool -> FilePath -> IO U.Domain
readWorkload answered path = do
    present <- doesFileExist path
    unless present (refuse format [Problem "artifact-missing" "declaration:artifacts.workload" (path ++ " does not exist")])
    bytes <- Bytes.readFile path
    let invalid found = refuse format [Problem "artifact-invalid" ("artifact:" ++ path) found]
    if answered
        then do
            document <- either invalid pure (Workload.decode bytes)
            either (\found -> invalid ("The workload does not form an exact-decimal domain: " ++ show found)) pure (Decimal.domain document)
        else do
            document <- either invalid pure (Workload.decodeOf @Cohort.Ungraded bytes)
            either (\found -> invalid ("The workload does not form an ungraded domain: " ++ show found)) pure (Inputs.ungraded document)

readMethod :: FilePath -> (Bytes.ByteString -> Measurement.MethodSpec) -> IO Measurement.Method
readMethod path specified = do
    present <- doesFileExist path
    unless present (refuse format [Problem "artifact-missing" "declaration:artifacts.measurement" (path ++ " does not exist")])
    program <- Bytes.readFile path
    case Measurement.prepare (specified program) of
        Right method -> pure method
        Left (Measurement.InvalidProgram found) -> refuse format [Problem "artifact-invalid" ("artifact:" ++ path) ("The measurement program does not load: " ++ show found)]
        Left (Measurement.UnboundSources sources) -> invalid "bindings" ("The program reads sources that no binding supplies: " ++ show (toList sources))
        Left (Measurement.UnreadBindings sources) -> invalid "bindings" ("Bindings supply sources that the program does not read: " ++ show (toList sources))
        Left (Measurement.MistypedField source field expected) -> invalid "bindings" ("The program reads " ++ show source ++ " as " ++ show expected ++ ", which " ++ show field ++ " is not")
        Left (Measurement.UndeclaredOutput found) -> invalid "sink" ("The program does not emit exactly one number to the declared sink and specification; it emits " ++ show found)
        Left found -> refuse format [Problem "invalid-value" "declaration:decisions.scoring" ("The declared method is not valid: " ++ show found)]
  where
    invalid field text = refuse format [Problem "invalid-value" ("declaration:decisions.scoring." ++ field) text]

readPolicy :: String -> FilePath -> IO Policy.Description
readPolicy name path = do
    present <- doesFileExist path
    unless present (refuse format [Problem "artifact-missing" ("declaration:artifacts." ++ name) (path ++ " does not exist")])
    when (any (`isSuffixOf` map toLower path) [".pt", ".safetensors"]) (refuse format [Problem "artifact-role" ("declaration:artifacts." ++ name) "Expected the inference policy description policy.json written by invar policy, not a checkpoint file"])
    bytes <- Bytes.readFile path
    case eitherDecodeStrict bytes :: Either String Value of
        Right (Object fields) | Fields.lookup "format" fields /= Just (String "invar-policy-v1") -> refuse format [Problem "artifact-role" ("declaration:artifacts." ++ name) "Expected an invar-policy-v1 description; learner and initialization records carry the learner's assembly, not the inference implementation"]
        _ -> either (\found -> refuse format [Problem "artifact-invalid" ("artifact:" ++ path) found]) pure (Policy.decodeDescription bytes)

digestBasis :: FilePath -> (Int, Reliance) -> IO (String, (String, String))
digestBasis base (index, entry) = do
    let at = "declaration:decisions.reliance[" ++ show index ++ "].basis"
    files <-
        traverse
            ( \name -> do
                present <- doesFileExist (base </> name)
                unless present (refuse format [Problem "artifact-missing" at (name ++ " does not exist relative to the declaration")])
                (,) name <$> Artifact.identity "Reliance basis" (base </> name)
            )
            (basis entry)
    serialized <- either (\found -> refuse format [Problem "invalid-value" at found]) pure (Prepare.basisBytes files)
    pure (premise entry, (authority entry, Artifact.hex (SHA256.hash serialized)))

declaration :: Value -> Check Declaration
declaration document =
    L.object top document `andThen` \fields ->
        L.only top ["format", "artifacts", "decisions"] fields
            *> formatted fields
            *> ( L.field "missing-decision" top fields "artifacts" `andThen` L.object artifactsPath `andThen` \artifacts ->
                    L.only artifactsPath ["workload", "reference_policy", "candidate_policy", "learner_policy", "measurement"] artifacts
                        *> ( L.field "missing-decision" top fields "decisions" `andThen` L.object decisionsPath `andThen` \decisions ->
                                decided artifacts decisions
                           )
               )
  where
    top = L.root "declaration"
    artifactsPath = L.child top "artifacts"
    decisionsPath = L.child top "decisions"
    formatted fields = L.field "invalid-value" top fields "format" `andThen` L.text "invalid-value" (L.child top "format") `andThen` \found -> if found == "invar-use-declaration-v1" then value () else problem "invalid-value" (L.render (L.child top "format")) "Expected invar-use-declaration-v1"
    artifact artifacts name = L.field "artifact-missing" artifactsPath artifacts name `andThen` L.text "artifact-missing" (L.child artifactsPath name)
    optionalArtifact artifacts name = case L.optionalField artifacts name of
        Nothing -> pure Nothing
        Just (String path) -> pure (Just (Text.unpack path))
        Just _ -> problem "invalid-value" (L.render (L.child artifactsPath name)) "Expected an artifact path"
    decision = L.field "missing-decision" decisionsPath
    said decisions name = decision decisions name `andThen` L.text "missing-decision" (L.child decisionsPath name)
    decided artifacts decisions =
        L.only decisionsPath ["purpose", "scoring", "context_tokens", "quality", "requirements", "protocols", "reliance"] decisions
            *> ( build
                    <$> (decision decisions "scoring" `andThen` scored artifacts `andThen` measured decisions)
                    <*> artifact artifacts "workload"
                    <*> artifact artifacts "reference_policy"
                    <*> artifact artifacts "candidate_policy"
                    <*> optionalArtifact artifacts "learner_policy"
                    <*> said decisions "purpose"
                    <*> (decision decisions "context_tokens" `andThen` L.positive (L.child decisionsPath "context_tokens"))
                    <*> (decision decisions "requirements" `andThen` requirements)
                    <*> (decision decisions "protocols" `andThen` protocolsOf)
                    <*> (decision decisions "reliance" `andThen` reliances)
               )
    build (chosen, scoringReview, lossValue, lossReview) workloadPath referencePath candidatePath learnerPath purposeText contextTokens (numericalValues, invarianceValues, requirementReview) (freeze, isolation, selection) relied =
        Declaration
            chosen
            workloadPath
            referencePath
            candidatePath
            learnerPath
            purposeText
            (toInteger contextTokens)
            (object ["numerical" .= numericalValues, "loss" .= lossValue, "invariance" .= invarianceValues])
            (freeze, isolation, selection)
            relied
            ( [("declaration:decisions.purpose", "Use: " ++ purposeText), ("declaration:decisions.scoring", scoringReview), ("declaration:decisions.context_tokens", "Every prompt with its response limit must fit in " ++ show contextTokens ++ " tokens.")]
                ++ lossReview
                ++ requirementReview
                ++ [("declaration:decisions.reliance[" ++ show index ++ "]", authority entry ++ " vouches for " ++ premise entry ++ " on the basis of " ++ show (basis entry) ++ ".") | (index, entry) <- zip [0 :: Int ..] relied]
            )
    scoringPath = L.child decisionsPath "scoring"
    scored artifacts found =
        L.object scoringPath found `andThen` \fields ->
            L.field "missing-decision" scoringPath fields "method" `andThen` L.text "missing-decision" (L.child scoringPath "method") `andThen` \case
                "exact-decimal" -> L.only scoringPath ["method"] fields *> unread artifacts *> value (ExactDecimal, "Each response is scored by exact-decimal: loss 0 when its final line states the expected number, 1 otherwise or when truncated.")
                "none" -> L.only scoringPath ["method"] fields *> unread artifacts *> value (Unmeasured, "No response is measured; the decision covers the numerical and invariance requirements only.")
                "declared" ->
                    L.only scoringPath ["method", "sink", "specification", "bindings", "lower", "upper", "orientation", "meaning"] fields
                        *> ( declare
                                <$> artifact artifacts "measurement"
                                <*> described fields scoringPath "sink"
                                <*> described fields scoringPath "specification"
                                <*> (L.field "missing-decision" scoringPath fields "bindings" `andThen` bindings (L.child scoringPath "bindings"))
                                <*> (L.field "missing-decision" scoringPath fields "lower" `andThen` L.rational (L.child scoringPath "lower"))
                                <*> (L.field "missing-decision" scoringPath fields "upper" `andThen` L.rational (L.child scoringPath "upper"))
                                <*> (described fields scoringPath "orientation" `andThen` orientation)
                                <*> described fields scoringPath "meaning"
                           )
                _ -> problem "unsupported" (L.render (L.child scoringPath "method")) "Expected exact-decimal, declared or none"
    unread artifacts = case L.optionalField artifacts "measurement" of
        Nothing -> value ()
        Just _ -> problem "invalid-value" (L.render (L.child artifactsPath "measurement")) "Only a declared scoring method reads a measurement program"
    declare path sinkName outputName bound lowerValue upperValue direction meaningText =
        ( Declared path (\program -> Measurement.MethodSpec program (Map.fromList bound) sinkName outputName lowerValue upperValue direction meaningText)
        , "Each response is measured by " ++ outputName ++ ", the program in " ++ path ++ " (" ++ meaningText ++ "), with values from " ++ exact lowerValue ++ " to " ++ exact upperValue ++ " where " ++ (case direction of Measurement.IncreasingLoss -> "higher"; Measurement.DecreasingLoss -> "lower") ++ " values are worse."
        )
    orientation name = case name of
        "increasing_loss" -> value Measurement.IncreasingLoss
        "decreasing_loss" -> value Measurement.DecreasingLoss
        _ -> problem "invalid-value" (L.render (L.child scoringPath "orientation")) "Expected increasing_loss or decreasing_loss"
    measured decisions (chosen, scoringReview) =
        let qualityPath = L.child decisionsPath "quality"
         in case (chosen, L.optionalField decisions "quality") of
                (Unmeasured, Nothing) -> value (chosen, scoringReview, Null, [])
                (Unmeasured, Just _) -> problem "invalid-value" (L.render qualityPath) "A contract without a measurement declares no quality budgets"
                (_, Nothing) -> problem "missing-decision" (L.render qualityPath) "A measured contract needs quality budgets"
                (_, Just found) -> (\(lossValue, lossReview) -> (chosen, scoringReview, lossValue, lossReview)) <$> quality found
    quality found =
        let qualityPath = L.child decisionsPath "quality"
         in L.object qualityPath found `andThen` \fields ->
                L.only qualityPath ["reference_ceiling", "regression_ceiling", "standard"] fields
                    *> ( ( \(referenceValue, referenceLimit, referenceReason) (regressionValue, regressionLimit, regressionReason) (standardValue, standardReview) ->
                            ( object ["reference_ceiling" .= referenceValue, "regression_ceiling" .= regressionValue, "standard" .= standardValue]
                            ,
                                [ ("declaration:decisions.quality.reference_ceiling", "The reference's mean task loss must be at most " ++ exact referenceLimit ++ ", because " ++ referenceReason ++ ".")
                                , ("declaration:decisions.quality.regression_ceiling", "The candidate may raise the mean task loss by at most " ++ exact regressionLimit ++ " over the reference, because " ++ regressionReason ++ ".")
                                , ("declaration:decisions.quality.standard", standardReview)
                                ]
                            )
                         )
                            <$> budget qualityPath fields "reference_ceiling"
                            <*> budget qualityPath fields "regression_ceiling"
                            <*> (L.field "missing-decision" qualityPath fields "standard" `andThen` standard (L.child qualityPath "standard"))
                       )
    budget parent fields name =
        let budgetPath = L.child parent name
         in L.field "missing-decision" parent fields name `andThen` L.object budgetPath `andThen` \entry ->
                L.only budgetPath ["limit", "rationale"] entry
                    *> ( (\limit reason -> (object ["limit" .= rationalValue limit, "rationale" .= reason], limit, reason))
                            <$> (L.field "missing-decision" budgetPath entry "limit" `andThen` L.rational (L.child budgetPath "limit"))
                            <*> (L.field "missing-decision" budgetPath entry "rationale" `andThen` L.text "missing-decision" (L.child budgetPath "rationale"))
                       )
    standard standardPath found =
        L.object standardPath found `andThen` \fields ->
            L.field "missing-decision" standardPath fields "kind" `andThen` L.text "missing-decision" (L.child standardPath "kind") `andThen` \kind -> case kind of
                "finite_domain" -> L.only standardPath ["kind"] fields *> value (object ["kind" .= kind], "The decision is the exact mean over the declared units; it makes no claim beyond them.")
                _
                    | kind `elem` ["population_hoeffding", "population_bernstein_mp2009"] ->
                        L.only standardPath ["kind", "population", "unit_sampling", "replicate_sampling", "reference_alpha", "regression_alpha", "family_alpha"] fields
                            *> ( ( \populationText unitText replicateText referenceAlpha regressionAlpha familyAlpha ->
                                    ( object ["kind" .= kind, "population" .= populationText, "unit_sampling" .= unitText, "replicate_sampling" .= replicateText, "reference_alpha" .= rationalValue referenceAlpha, "regression_alpha" .= rationalValue regressionAlpha, "family_alpha" .= rationalValue familyAlpha]
                                    , "Upper confidence bounds (" ++ kind ++ ") hold for the population '" ++ populationText ++ "', with alphas " ++ exact referenceAlpha ++ " for the reference loss and " ++ exact regressionAlpha ++ " for the increase, within a family alpha of " ++ exact familyAlpha ++ "."
                                    )
                                 )
                                    <$> described fields standardPath "population"
                                    <*> described fields standardPath "unit_sampling"
                                    <*> described fields standardPath "replicate_sampling"
                                    <*> alpha fields standardPath "reference_alpha"
                                    <*> alpha fields standardPath "regression_alpha"
                                    <*> alpha fields standardPath "family_alpha"
                               )
                    | otherwise -> problem "unsupported" (L.render (L.child standardPath "kind")) "Expected finite_domain, population_hoeffding or population_bernstein_mp2009"
    described fields parent name = L.field "missing-decision" parent fields name `andThen` L.text "missing-decision" (L.child parent name)
    alpha fields parent name = L.field "missing-decision" parent fields name `andThen` L.rational (L.child parent name)
    requirements found =
        let requirementsPath = L.child decisionsPath "requirements"
         in L.object requirementsPath found `andThen` \fields ->
                L.only requirementsPath ["numerical", "invariance"] fields
                    *> ( (\(numericalValues, numericalReview) (invarianceValues, invarianceReview) -> (numericalValues, invarianceValues, numericalReview ++ invarianceReview))
                            <$> (L.field "missing-decision" requirementsPath fields "numerical" `andThen` entries (L.child requirementsPath "numerical") numerical)
                            <*> (L.field "missing-decision" requirementsPath fields "invariance" `andThen` entries (L.child requirementsPath "invariance") invariance)
                       )
    entries entriesPath single found = L.list entriesPath found `andThen` \values -> (\checked -> (map fst checked, map snd checked)) <$> traverse (\(index, entry) -> single (L.item entriesPath index) entry) (zip [0 ..] values)
    numerical entryPath found =
        L.object entryPath found `andThen` \fields ->
            L.only entryPath ["relation", "probe_steps", "rationale"] fields
                *> ( (\relation steps reason -> (object ["relation" .= relation, "probe_steps" .= steps, "rationale" .= reason], (L.render entryPath, "Admission requires the numerical relation " ++ relationName relation ++ " for every input, because " ++ reason ++ ".")))
                        <$> L.field "missing-decision" entryPath fields "relation"
                        <*> maybe (value (Array mempty)) value (L.optionalField fields "probe_steps")
                        <*> (L.field "missing-decision" entryPath fields "rationale" `andThen` L.text "missing-decision" (L.child entryPath "rationale"))
                   )
    invariance entryPath found =
        L.object entryPath found `andThen` \fields ->
            L.only entryPath ["relation", "executions", "rationale"] fields
                *> ( (\relation count reason -> (object ["relation" .= relation, "executions" .= count, "rationale" .= reason], (L.render entryPath, "Across " ++ show count ++ " candidate executions under different schedules, " ++ relationName relation ++ " must be identical, because " ++ reason ++ ".")))
                        <$> L.field "missing-decision" entryPath fields "relation"
                        <*> (L.field "missing-decision" entryPath fields "executions" `andThen` L.natural (L.child entryPath "executions") `andThen` \count -> if count >= 2 then value count else problem "invalid-value" (L.render (L.child entryPath "executions")) "Invariance needs at least two executions")
                        <*> (L.field "missing-decision" entryPath fields "rationale" `andThen` L.text "missing-decision" (L.child entryPath "rationale"))
                   )
    protocolsOf found =
        let protocolsPath = L.child decisionsPath "protocols"
         in L.object protocolsPath found `andThen` \fields ->
                L.only protocolsPath ["freeze", "isolation", "selection"] fields
                    *> ((,,) <$> described fields protocolsPath "freeze" <*> described fields protocolsPath "isolation" <*> described fields protocolsPath "selection")
    reliances found =
        let reliancePath = L.child decisionsPath "reliance"
         in L.list reliancePath found `andThen` \values -> traverse (\(index, entry) -> relianceEntry (L.item reliancePath index) entry) (zip [0 ..] values)
    relianceEntry entryPath found =
        L.object entryPath found `andThen` \fields ->
            L.only entryPath ["premise", "authority", "basis"] fields
                *> ( Reliance
                        <$> described fields entryPath "premise"
                        <*> described fields entryPath "authority"
                        <*> (L.field "missing-decision" entryPath fields "basis" `andThen` L.list (L.child entryPath "basis") `andThen` \names -> if null names then problem "missing-decision" (L.render (L.child entryPath "basis")) "A basis needs at least one file" else traverse (\(index, name) -> L.text "invalid-value" (L.item (L.child entryPath "basis") index) name) (zip [0 ..] names))
                   )
    relationName (Object fields) = case Fields.lookup (Key.fromString "kind") fields of
        Just (String kind) -> show kind
        _ -> "(unnamed)"
    relationName _ = "(unnamed)"

rationalValue :: Rational -> Value
rationalValue number = object ["numerator" .= numerator number, "denominator" .= denominator number]

exact :: Rational -> String
exact number = show (numerator number) ++ "/" ++ show (denominator number)

options :: [OptDescr (String, String)]
options = O.descriptions [("declaration", "Use declaration (invar-use-declaration-v1)"), ("execution", "Execution plan (invar-use-execution-v1)"), ("output", "Path of the contract to write; must not exist")]
