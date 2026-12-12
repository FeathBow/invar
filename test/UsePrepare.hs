{-# LANGUAGE OverloadedStrings #-}

module UsePrepare (usePrepare) where

import Control.Monad (forM_)
import Data.Aeson (Value (..), object, (.=))
import Data.ByteString.Char8 qualified as Bytes
import Data.Either (isLeft)
import Data.List (nub, sort)
import Data.Ratio ((%))
import Hedgehog
import Invar.Numerical qualified as N
import Invar.Paths qualified as P
import Invar.Use qualified as U
import Invar.Use.Prepare qualified as Prepare
import UseAdmission (contractFor)
import UseBernstein (contract, seedTotal, unchanged, unitTotal)
import UseFixture qualified as F

usePrepare :: Group
usePrepare =
    Group
        "Contract preparation"
        [ ("predicted premises equal those an admission relies on", once predicted)
        , ("the basis digest follows the fixed serialization", once basis)
        , ("units follow the domain's aggregation, not the input count", once counted)
        , ("a training path relation declares path premises", once pathPremises)
        , ("scored and probed relations declare their own premises", once scorePremises)
        , ("declared relations are classified only when they decode", once declaredRelations)
        ]
  where
    once = withTests 1 . property

relied :: U.UseContract -> U.BoundRun -> PropertyT IO [U.Premise]
relied requested supplied = do
    observed <- evalEither (U.observe supplied)
    case U.admit requested (U.establish (U.Required (U.scope observed) (U.criterion requested)) observed) of
        U.Admitted result -> pure (sort (nub (map (U.premise . U.supporting) (U.conditions result))))
        other -> annotateShow other >> failure

predicted :: PropertyT IO ()
predicted = do
    finite <- F.fixture F.trials
    finiteContract <- contractFor finite
    relied finiteContract finite >>= (=== Prepare.expectedPremises finiteContract)
    repeated <- F.repeated 2 F.trials
    base <- contractFor repeated
    let invariant = base {U.criterion = (U.criterion base) {U.invarianceRequirements = [U.InvarianceRequirement N.SameBehaviorBits 3 "Fixture invariance only"]}}
    relied invariant repeated >>= (=== Prepare.expectedPremises invariant)
    population <- F.fixture (unchanged unitTotal)
    bernstein <- contract population
    relied bernstein population >>= (=== Prepare.expectedPremises bernstein)

basis :: PropertyT IO ()
basis = do
    let files = [("isolation/log.txt", "229fbbd5cefa5a379910e6719e9eaa46ca7f3a58a54f7c32a6ab8d80ff331569"), ("freeze/record.md", "a9621fd401cf5a3fb3a314be62455fc19a1f0a478381a0c03562485f98c0e207")]
    serialized <- evalEither (Prepare.basisBytes files)
    serialized === Bytes.pack "[[\"freeze/record.md\",\"a9621fd401cf5a3fb3a314be62455fc19a1f0a478381a0c03562485f98c0e207\"],[\"isolation/log.txt\",\"229fbbd5cefa5a379910e6719e9eaa46ca7f3a58a54f7c32a6ab8d80ff331569\"]]"
    Prepare.basisBytes [("a\"b\nc", "d")] === Right (Bytes.pack "[[\"a\\\"b\\nc\",\"d\"]]")
    assert (all (isLeft . Prepare.basisBytes) [[], [("/abs/file", "x")], [("a/../b", "x")], [("./a", "x")], [("a", "x"), ("a", "y")], [("a\\b", "x")]])

counted :: PropertyT IO ()
counted = do
    population <- F.fixture (unchanged unitTotal)
    bernstein <- contract population
    let report = Prepare.units bernstein
    Prepare.inputCount report === fromIntegral (unitTotal * seedTotal)
    Prepare.unitCount report === fromIntegral unitTotal
    Prepare.seedsPerUnit report === [(fromIntegral seedTotal, fromIntegral unitTotal)]
    Prepare.candidateExecutions report === 1

pathPremises :: PropertyT IO ()
pathPremises = do
    supplied <- F.fixture F.trials
    base <- contractFor supplied
    let requested = base {U.criterion = (U.criterion base) {U.numericalRequirements = [U.NumericalRequirement (N.PerTokenLogGapWithin N.Candidate 1) [] "Training path only"]}}
    assert (all (`elem` Prepare.expectedPremises requested) [U.PathAuthenticity, U.PathBehavior])

scorePremises :: PropertyT IO ()
scorePremises = do
    supplied <- F.fixture F.trials
    base <- contractFor supplied
    let scored relation = base {U.criterion = (U.criterion base) {U.numericalRequirements = [U.NumericalRequirement (N.ScoredPath N.Candidate relation) [] "Score only"]}}
        probed = base {U.criterion = (U.criterion base) {U.numericalRequirements = [U.NumericalRequirement (N.FullVocabularyKLWithin N.Candidate N.ReferenceToCandidate (1 % 2)) [0, 1] "Probe only"]}}
    forM_ [P.SameWords, P.PerTokenLogGapWithin (1 % 2), P.PathLogRatioWithin (1 % 2)] $ \relation ->
        assert (all (`elem` Prepare.expectedPremises (scored relation)) [U.ScoreAuthenticity, U.ScoredBehavior, U.OwnCacheScoring, U.ScoringCorrespondence])
    assert (all (`elem` Prepare.expectedPremises probed) [U.ProbeAuthenticity, U.FullVocabularyBehavior, U.OwnCacheProbing, U.ProbingCorrespondence, U.VocabularyCorrespondence])

declaredRelations :: PropertyT IO ()
declaredRelations = do
    let relation kind fields = object (("kind" .= String kind) : fields)
        budget = ["budget" .= object ["numerator" .= (1 :: Int), "denominator" .= (2 :: Int)]]
        learner = ["learner" .= String "candidate"]
        classes value = (\decoded -> (Prepare.trainingRelation decoded, Prepare.scoredRelation decoded, Prepare.probedRelation decoded)) <$> U.decodeRelation value
    forM_ ["reference", "candidate"] $ \side -> do
        classes (relation (side <> "-path-words") []) === Just (False, True, False)
        classes (relation (side <> "-path-token-log-gap") budget) === Just (False, True, False)
        classes (relation (side <> "-path-log-ratio") budget) === Just (False, True, False)
    classes (relation "training-path-token-log-gap" (learner ++ budget)) === Just (True, False, False)
    classes (relation "full-vocabulary-kl" (["path" .= String "reference", "direction" .= String "reference-candidate"] ++ budget)) === Just (False, False, True)
    forM_ [relation "reference-path-typo" budget, relation "training-path-typo" (learner ++ budget), relation "full-vocabulary" budget] $ \value ->
        classes value === Nothing
