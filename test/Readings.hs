{-# LANGUAGE LambdaCase #-}
{-# LANGUAGE OverloadedStrings #-}
{-# LANGUAGE TypeApplications #-}

module Readings (readings) where

import BatchCalls (quote)
import Calls qualified as Fixture
import Control.Monad (forM, void)
import Data.Aeson (Value (..), encode, object, toJSON, (.=))
import Data.Aeson.KeyMap qualified as Fields
import Data.Bifunctor (first)
import Data.ByteString.Char8 qualified as Char
import Data.ByteString.Lazy qualified as Lazy
import Data.Map.Strict qualified as Map
import Hedgehog
import Invar.Async.Entry qualified as Entry
import Invar.Cohort qualified as C
import Invar.History.Runtime qualified as History
import Invar.Infer qualified as Infer
import Invar.Infer.Invocation qualified as Invocation
import Invar.Infer.Observation qualified as Inference
import Invar.Infer.Trajectory (Trajectory)
import Invar.Infer.Trajectory qualified as Trajectory
import Invar.Learn qualified as L
import Invar.Learn.Algorithm qualified as Algorithm
import Invar.Learn.Worker qualified as Learner
import Invar.Loop qualified as Loop
import Invar.Policy qualified as Policy
import Invar.Rollout qualified as R
import Invar.Runtime qualified as Runtime
import Invar.Score qualified as Score
import Invar.Spec.Invocation qualified as V
import Invar.Spec.Load qualified as Load
import Invar.Store qualified as Store
import Invar.Teacher qualified as Teacher
import Invar.Transcript qualified as Transcript
import Invar.Worker qualified as Worker
import Invar.Workload qualified as Workload
import LearnerFixture qualified as F
import Numeric.Natural (Natural)
import Restarts (branch, entries, interrupted, rollouts, snapshot)
import Scores (answered)
import Sessions qualified
import Store (workspace)
import System.Directory (createDirectory)
import System.FilePath ((</>))

readings :: Group
readings =
    Group
        "Teacher readings across a restart"
        [ ("a distillation run resumed while its cohort is partly complete keeps the acknowledged rollouts with their teacher readings, asks the teacher only about the rollouts it produces again, and learns from the kept readings", once kept)
        , ("a resume whose declared teacher differs from the one that read the kept rollouts is refused by the replay before anything is written, and the run then resumes under the teacher that read them", once changed)
        ]
  where
    once = withTests 1 . property

data Fixture = Fixture {base :: FilePath, chosen :: Runtime.RunOf C.Ungraded, scorer :: Worker.Worker}

teacher :: Algorithm.Teacher
teacher = Algorithm.Teacher "teacher-model" "teacher-revision" (replicate 64 '6') (L.tokenizer F.configured) (replicate 64 '7') (replicate 64 '8') (Infer.temperature Fixture.request) "none" "processed" "forced"

taught :: L.Settings
taught = F.configured {L.algorithm = L.Opd teacher}

-- One update of the five session members at staleness zero. The student answers the first rollout under bindings 0 to 4 and, in a run cut before member 3's completion and resumed, members 3, 1 and 2 under bindings 11, 9 and 10. The run reserves a teacher call for each rollout after its session returns, in execution order: 5 to 9 for the first rollout, 13 to 15 for the resumed one, after the three the cut run had journaled. The learner answers the plan with the first readings under binding 10 and the plan that keeps the readings of members 4 and 0 under binding 16.
prepared :: PropertyT IO Fixture
prepared = do
    root <- workspace
    let settings = taught
        initial = L.policy settings
        backend = Loop.Backend "/bin/sh" "/bin/sh" (root </> "inference.sh") Nothing R.Serial (root </> "learner.sh") Nothing Learner.Process root [[]] Learner.Process
        config = Loop.Config backend (root </> "run") (root </> "input") (root </> "reference") settings Store.RenameExclusive
        scoring = Loop.scoring config (Loop.Checkpoint "" initial (L.learner settings))
        sessions = [(0, Sessions.execution), (8, [3, 1, 2])]
    described <- evalEither (Policy.describe ("test-model", "test-revision") (initial, L.tokenizer settings, L.behaviorBase settings, L.behaviorAssembly settings))
    evalIO (createDirectory (root </> "input") >> Policy.stageDescription (root </> "input" </> "policy.json") described)
    inferring <- rollouts root settings [(offset, initial, picked) | (offset, picked) <- sessions]
    evalIO (writeFile (root </> "inference.sh") inferring)
    planned <- evalEither (Infer.prepare Fixture.request {Infer.artifact = initial})
    bound <- evalEither (Infer.bindPolicy described planned)
    produced <- forM sessions $ \(offset, picked) -> do
        calls <- evalEither (traverse (\member -> Invocation.prepare (V.ordinal (offset + member)) bound) picked)
        returned <- evalIO (Worker.runSession (Worker.Worker "/bin/sh" (root </> "inference.sh") root "unused" [] Nothing) scoring (Transcript.echoing (const (pure ()))) calls)
        zip picked <$> evalEither returned
    (_, events) <- Fixture.setupWith Fixture.request {Infer.artifact = initial}
    scored <- traverse (score events) (zip (concat produced) ([5 .. 9] ++ [13 .. 15]))
    script <- evalEither (first show (teaching scored))
    let named = [(member, reading) | ((member, _), (_, _, reading)) <- zip (concat produced) scored]
        whole = Map.fromList [("member" ++ show member, reading) | (member, reading) <- take 5 named]
        resumed = Map.fromList [("member" ++ show member, reading) | (member, reading) <- take 2 named ++ drop 5 named]
    learning <- learners root config (settings, described) [(10, whole), (16, resumed)]
    evalIO $ do
        writeFile (root </> "teacher.sh") script
        writeFile (root </> "learner.sh") (unlines (["IFS= read -r input || exit 21", "if false; then :"] ++ learning ++ ["fi", "exit 26"]))
    document <- evalEither (Workload.decodeOf @C.Ungraded (Lazy.toStrict (encode [object ["tasks" .= map task [0 .. 4 :: Natural], "order" .= Sessions.execution, "delivery" .= Sessions.arrival]])))
    pure (Fixture root (Runtime.Run config 0 document) (Worker.Worker "/bin/sh" (root </> "teacher.sh") root (root </> "teacher.safetensors") [] Nothing))
  where
    task index = object ["name" .= ("member" ++ show index), "prompt" .= Infer.prompt Fixture.request, "tokens" .= Infer.tokens Fixture.request, "temperature" .= Infer.temperature Fixture.request, "seed" .= Infer.seed Fixture.request]

-- The teacher's answer to the call the run makes for one rollout, and the reading the run admits from it.
score :: [Value] -> ((Natural, Trajectory), Natural) -> PropertyT IO (Score.Call, [Value], L.Reading)
score events ((_, sampled), ordinal) = do
    planned <- evalEither (Teacher.prepare teacher (Inference.sampled sampled))
    call <- evalEither (Score.bind (V.ordinal ordinal) planned)
    loaded <- case filter ((== String "loaded_adapter") . Fixture.field "stage") events of
        Object fields : _ -> pure (Object (Fields.delete "scope" fields))
        _ -> failure
    answers <- answered loaded (Infer.requested (Score.target planned), (toJSON (Algorithm.teacherModel teacher), toJSON (Algorithm.teacherRevision teacher))) (planned, call) (Inference.describeSource (Inference.sampled sampled), Trajectory.result sampled)
    reading <- evalEither (Score.admit call 0 (Fixture.wire answers) >>= first Score.Protocol . Teacher.reading)
    pure (call, answers, reading)

-- One branch per teacher call: the load and consumption, the permission they earn, then the score.
teaching :: [(Score.Call, [Value], L.Reading)] -> Either Score.Error String
teaching scored = do
    branches <- forM scored $ \(call, answers, _) -> do
        (_, permitted) <- Score.authorize Load.empty call (Fixture.wire (take 2 answers))
        pure ["elif test \"$input\" = " ++ quote (Char.unpack (Score.input call)) ++ "; then", emit (take 2 answers), "IFS= read -r permission || exit 22", "test \"$permission\" = " ++ quote (Char.unpack (Score.permission permitted)) ++ " || exit 23", emit (drop 2 answers), "exit 0"]
    pure (unlines (["IFS= read -r input || exit 21", "if false; then :"] ++ concat branches ++ ["fi", "exit 31"]))
  where
    emit values = "printf '%s\\n' " ++ unwords (map (quote . Char.unpack) (Char.lines (Fixture.wire values)))

-- One learner branch per binding, each answering the distillation plan of the first rollout's batch under its own readings.
learners :: FilePath -> Loop.Config -> (L.Settings, Policy.Description) -> [(Natural, Map.Map String L.Reading)] -> PropertyT IO [String]
learners root config (settings, described) variants = do
    let directory = root </> "prepared"
        initial = L.policy settings
        scheduled = settings {L.schedule = L.Schedule 0 0 0 initial}
    evalIO (createDirectory directory)
    options <- Sessions.optionsWith directory 1 0 (initial, if initial == L.reference settings then Nothing else Just (L.reference settings))
    bound <- evalEither (first show (Loop.bindTasks described (C.tasks (R.definition options))))
    branches <- evalIO $ R.withConfiguredDriver R.Serial (R.worker options, R.sessions options) $ \driver -> do
        batch <- R.run driver options {R.definition = C.Definition initial [task {C.grade = C.Ungraded} | task <- bound], R.reference = Loop.scoring config (Loop.Checkpoint "" initial (L.learner settings))} >>= F.require
        forM (zip [0 ..] variants) $ \(index, (ordinal, given)) -> do
            planned <- F.require (L.distilled scheduled given batch)
            branch root index <$> F.prepare root (index, V.ordinal ordinal) planned
    concat <$> evalEither branches

interpreter :: Fixture -> FilePath -> Value -> Either String (Loop.Config, Natural)
interpreter fixture directory _ = case chosen fixture of
    Runtime.Run config lag _ -> Right (config {Loop.root = directory}, lag)

ran :: Fixture -> PropertyT IO FilePath
ran fixture = do
    outcome <- evalIO (Runtime.distill (scorer fixture) (chosen fixture) Null)
    either (\problem -> annotateShow problem >> failure) pure outcome
    pure (base fixture </> "run")

-- A copy of the run cut just before member 3's completion: members 4 and 0 completed with their readings, and member 3 has a reading but no completion that acknowledges it.
cut :: Fixture -> PropertyT IO FilePath
cut fixture = do
    output <- ran fixture
    let copy = base fixture </> "partial"
    interrupted output copy (\case Entry.Happened (Entry.Completed _ _ 3 _) -> True; _ -> False) ["generation1"]
    pure copy

kept :: PropertyT IO ()
kept = do
    fixture <- prepared
    copy <- cut fixture
    outcome <- evalIO (Runtime.resume copy (interpreter fixture copy) (const (Right (scorer fixture))))
    either (\problem -> annotateShow problem >> failure) pure outcome
    recorded <- entries copy
    let later = drop 1 (dropWhile (not . restarting) recorded)
    [(request, bound) | Entry.Dispatched request _ _ bound _ <- later] === zip [3, 1, 2] (map V.ordinal [11, 9, 10])
    [(request, bound) | Entry.Taught request bound _ <- later] === zip [3, 1, 2] (map V.ordinal [13, 14, 15])
    void (evalIO (History.inspect copy (interpreter fixture copy)) >>= evalEither)
  where
    restarting Entry.Restarted {} = True
    restarting _ = False

changed :: PropertyT IO ()
changed = do
    fixture <- prepared
    copy <- cut fixture
    before <- evalIO (snapshot copy)
    let other = teacher {Algorithm.teacherAdapter = replicate 64 '9'}
        replaced _ = case chosen fixture of
            Runtime.Run config lag _ -> Right (config {Loop.root = copy, Loop.settings = taught {L.algorithm = L.Opd other}}, lag)
    outcome <- evalIO (Runtime.resume copy replaced (const (Right (scorer fixture))))
    case outcome of
        Left (Runtime.Recovery problem) -> problem === show (Score.Protocol "Score consumption differs from the complete declared call")
        unexpected -> annotateShow unexpected >> failure
    evalIO (snapshot copy) >>= (=== before)
    resumed <- evalIO (Runtime.resume copy (interpreter fixture copy) (const (Right (scorer fixture))))
    either (\problem -> annotateShow problem >> failure) pure resumed
