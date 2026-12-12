{-# LANGUAGE GADTs #-}
{-# LANGUAGE OverloadedStrings #-}

module Invar.Runtime (Error (..), RunOf (..), Run, Interpreted (..), run, distill, resume, interpret, declarationOf, recovering) where

import Control.Concurrent (forkFinally, killThread)
import Control.Concurrent.Chan (Chan, newChan, readChan, writeChan)
import Control.Concurrent.MVar (MVar, modifyMVar, modifyMVar_, newEmptyMVar, newMVar, putMVar, readMVar, tryPutMVar, tryReadMVar)
import Control.Exception (SomeAsyncException, bracket, finally, fromException, throwIO, try)
import Control.Monad (forM, forM_, forever, unless, void, when)
import Data.Aeson (Object, Value, encode, object, (.:), (.=))
import Data.Aeson.KeyMap qualified as Fields
import Data.Aeson.Types (parseEither)
import Data.Bifunctor (first)
import Data.ByteString.Char8 qualified as Char
import Data.ByteString.Lazy qualified as Lazy
import Data.IORef (IORef, atomicModifyIORef', newIORef, readIORef, writeIORef)
import Data.List (genericLength, genericTake)
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Maybe (isJust)
import Data.Text (Text)
import GHC.Clock (getMonotonicTime)
import Invar.Async.Core (Attempt (..), Command (..), Epoch (..), Event (..), Worker (..))
import Invar.Async.Core qualified as Core
import Invar.Async.Entry qualified as Entry
import Invar.Async.Plan (Declared (..), Request (..), Update (..), Version (..))
import Invar.Async.Plan qualified as Plan
import Invar.Async.Recorded qualified as Recorded
import Invar.Async.Replay qualified as Replay
import Invar.Cohort qualified as C
import Invar.Infer.Observation qualified as Inference
import Invar.Infer.Replay qualified as Logged
import Invar.Infer.Trajectory (Trajectory)
import Invar.Infer.Trajectory qualified as Trajectory
import Invar.Journal qualified as Journal
import Invar.Learn qualified as L
import Invar.Learn.Algorithm qualified as Algorithm
import Invar.Learn.Protocol qualified as P
import Invar.Learn.Stream qualified as S
import Invar.Learn.Worker qualified as W
import Invar.Learn.Worker.Observation qualified as Observation
import Invar.Learn.Worker.Owner qualified as Owner
import Invar.Learn.Worker.Resident qualified as Resident
import Invar.Loop qualified as Loop
import Invar.Loop.Owner qualified as Joint
import Invar.Policy qualified as Policy
import Invar.Rollout qualified as R
import Invar.Rollout.Internal qualified as Internal
import Invar.Score qualified as Score
import Invar.Score.Resident qualified as Hosted
import Invar.Score.Worker qualified as Scoring
import Invar.Spec.Invocation qualified as V
import Invar.Store qualified as Store
import Invar.Teacher qualified as Teacher
import Invar.Transcript qualified as Transcript
import Invar.Worker qualified as Worker
import Invar.Workload qualified as Workload
import Numeric.Natural (Natural)
import System.Directory (canonicalizePath, createDirectory, getCurrentDirectory, withCurrentDirectory)
import System.FilePath ((</>))
import System.IO.Error (tryIOError)

data Error = Declaration String | Recovery String | Rollout R.Error | Admission L.Error | Learning W.Failure | Teaching String | Unresolved Natural Error | Crashed String
    deriving (Show)

data RunOf grade = Run Loop.Config Natural (Workload.DocumentOf grade)

type Run = RunOf C.Graded

data Interpreted = Rewarded Run | Distilled Algorithm.Teacher (RunOf C.Ungraded)

data Learning grade where
    Grouping :: Learning C.Graded
    Distilling :: Worker.Worker -> Algorithm.Teacher -> MVar (Map Natural (Map String L.Reading)) -> Learning C.Ungraded

data Scorer grade where
    Absent :: Scorer C.Graded
    Present :: (Natural -> V.Binding -> Score.Call -> IO (Either Scoring.Failure Score.Report)) -> Scorer C.Ungraded

data Published = Published Loop.Checkpoint Policy.Description

data Origin = Origin Core.State [Command] (Map Natural Published) Natural Natural Natural (Map Natural (Map String L.Reading)) (Map Natural Logged.Logged)

data Resumed = forall grade. (C.Grade grade) => Resumed FilePath (Learning grade) (RunOf grade) Plan.Plan [Entry.Generation] Origin

data Shared scope grade = Shared
    { config :: Loop.Config
    , staleness :: Natural
    , plan :: Plan.Plan
    , cycles :: [String -> Either String (Loop.CycleOf grade)]
    , offsets :: [Natural]
    , recorder :: Recorder
    , core :: MVar Core.State
    , published :: MVar (Map Natural Published)
    , batches :: MVar (Map Natural (MVar (R.BatchOf scope grade)))
    , retained :: Map Natural (Map Request Trajectory)
    , pending :: MVar (Map Natural [Request])
    , cohorts :: Chan (Natural, Natural)
    , updates :: Chan (Natural, Attempt)
    , finished :: MVar (Either Error ())
    , invoked :: MVar (Maybe Natural)
    , driver :: R.Driver scope
    , runner :: Owner.Runner
    , learning :: Learning grade
    , scorer :: Scorer grade
    }

data Recorder = Recorder
    { journal :: Journal.Journal
    , transcripts :: FilePath
    , numbers :: MVar Natural
    , epoch :: Natural
    , processOf :: MVar (Map Natural Natural)
    , launching :: MVar (Maybe Transcript.Transcript)
    , owning :: MVar (Maybe Natural)
    }

run :: Run -> Value -> IO (Either Error ())
run = launch Grouping

distill :: Worker.Worker -> RunOf C.Ungraded -> Value -> IO (Either Error ())
distill worker selected@(Run chosen _ _) arguments = case L.algorithm (Loop.settings chosen) of
    L.Opd teacher -> newMVar Map.empty >>= \readings -> launch (Distilling worker teacher readings) selected arguments
    L.Grpo _ -> pure (Left (Declaration "A distillation run needs distillation settings"))

launch :: (C.Grade grade) => Learning grade -> RunOf grade -> Value -> IO (Either Error ())
launch learned selected@(Run chosen _ document) arguments = do
    prepared <- prepare (method learned) selected
    case prepared of
        Left problem -> pure (Left problem)
        Right (planned, initial) -> do
            started <- getCurrentDirectory
            createDirectory (Loop.root chosen)
            createDirectory (Loop.root chosen </> "transcripts")
            Journal.with (Loop.root chosen </> "journal.jsonl") (Entry.encode (Entry.Declared started (Fields.fromList ["arguments" .= arguments, "workload" .= Workload.value document]))) $ \recorded -> do
                let (state, commands) = Core.start planned
                begin learned selected planned (Origin state commands (Map.singleton 0 initial) 0 0 0 Map.empty Map.empty) recorded

resume :: FilePath -> (Value -> Either String (Loop.Config, Natural)) -> (Value -> Either String Worker.Worker) -> IO (Either Error ())
resume directory interpreter teachers = do
    target <- canonicalizePath directory
    either Left id <$> Journal.resume (target </> "journal.jsonl") (admit target (interpreter, teachers)) proceed

admit :: FilePath -> (Value -> Either String (Loop.Config, Natural), Value -> Either String Worker.Worker) -> [Object] -> IO (Either Error Resumed)
admit target (interpreter, teachers) recorded = case traverse (parseEither Entry.decode) recorded of
    Left problem -> pure (Left (Recovery problem))
    Right (Entry.Declared started declared : later) ->
        withCurrentDirectory started $ case declaredRun interpreter declared of
            Left problem -> pure (Left problem)
            Right (arguments, chosen, lag, workload) -> case L.algorithm (Loop.settings chosen) of
                L.Grpo _ -> locate target chosen lag workload >>= either (pure . Left) (replayed started later Grouping)
                L.Opd teacher -> case teachers arguments of
                    Left problem -> pure (Left (Declaration problem))
                    Right worker -> do
                        readings <- newMVar Map.empty
                        locate target chosen lag workload >>= either (pure . Left) (replayed started later (Distilling worker teacher readings))
    _ -> pure (Left (Recovery "The journal does not start with a run declaration"))
  where
    replayed :: (C.Grade grade) => FilePath -> [Entry.Entry] -> Learning grade -> RunOf grade -> IO (Either Error Resumed)
    replayed started later learned selected@(Run chosen _ _) = do
        prepared <- declarationOf (method learned) selected
        case prepared of
            Left problem -> pure (Left problem)
            Right replaying -> do
                found <- tryIOError ((,) <$> Recorded.transcripts (Loop.root chosen) later <*> Recorded.generations (Loop.root chosen))
                pure $ do
                    (transcribed, observed) <- first (Recovery . ("A transcript or a generation cannot be read: " ++) . show) found
                    (resumedState, commands) <- first Recovery (Replay.resume replaying later transcribed observed)
                    pure (Resumed started learned selected (Replay.plan replaying) observed (origin chosen (Replay.plan replaying) selected resumedState commands))

interpret :: FilePath -> (Value -> Either String (Loop.Config, Natural)) -> Object -> IO (Either Error Interpreted)
interpret target interpreter declared = case declaredRun interpreter declared of
    Left problem -> pure (Left problem)
    Right (_, chosen, lag, workload) -> case L.algorithm (Loop.settings chosen) of
        L.Grpo _ -> fmap Rewarded <$> locate target chosen lag workload
        L.Opd teacher -> fmap (Distilled teacher) <$> locate target chosen lag workload

declaredRun :: (Value -> Either String (Loop.Config, Natural)) -> Object -> Either Error (Value, Loop.Config, Natural, Value)
declaredRun interpreter declared = do
    (arguments, workload) <- first Declaration (parseEither (\fields -> (,) <$> fields .: "arguments" <*> fields .: "workload") declared)
    (chosen, lag) <- first Declaration (interpreter arguments)
    pure (arguments, chosen, lag, workload)

locate :: (Workload.Declared grade) => FilePath -> Loop.Config -> Natural -> Value -> IO (Either Error (RunOf grade))
locate target chosen lag workload = case Workload.decodeOf (Lazy.toStrict (encode workload)) of
    Left problem -> pure (Left (Declaration problem))
    Right document -> do
        same <- (== target) <$> canonicalizePath (Loop.root chosen)
        pure (if same then Right (Run chosen lag document) else Left (Declaration "The declared output directory is not the run's directory"))

origin :: Loop.Config -> Plan.Plan -> RunOf grade -> Replay.Replayed grade -> [Command] -> Origin
origin chosen planned selected replayed commands = Origin (Replay.state replayed) commands versions (Replay.epoch floors) (Replay.identity floors) (Replay.numbered floors) restored retained
  where
    floors = Replay.floors replayed
    versions = Map.mapWithKey (\version (policy, learner, described) -> Published (Loop.Checkpoint (located version) policy learner) described) (Replay.versions replayed)
    located version = if version == 0 then Loop.checkpoint chosen else Loop.root chosen </> ("generation" ++ show version)
    restored =
        Map.fromListWith
            Map.union
            [ (update, Map.singleton (Workload.name (tasks !! index)) reading)
            | (bound, reading) <- Map.toList (Replay.teacherReadings replayed)
            , Just (request, _) <- [Map.lookup bound (Replay.statuses replayed)]
            , Map.member (Request request) (Core.results (Replay.state replayed))
            , Just (Update update) <- [Plan.owner planned (Request request)]
            , let position = fromIntegral update :: Int
            , position < length (Workload.cycles document)
            , let offset = offsets !! position
            , request >= offset
            , let index = fromIntegral (request - offset) :: Int
                  tasks = Workload.tasks (Workload.cycles document !! position)
            , index < length tasks
            ]
    offsets = scanl (+) 0 (counts selected)
    retained = Map.filterWithKey (\request _ -> Map.member (Request request) (Core.results (Replay.state replayed))) (Replay.rollouts replayed)
    document = case selected of
        Run _ _ value -> value

assemble :: (C.Grade grade) => [String -> Either String (Loop.CycleOf grade)] -> Map Natural Published -> Plan.Plan -> Natural -> Natural -> Map Request Trajectory -> Either String (R.BatchOf scope grade)
assemble cycles versions planned lag update trajectories = do
    Declared requests _ <- maybe (Left "An update has no declaration") Right (Plan.declared planned (Update update))
    when (any (`Map.notMember` trajectories) requests) (Left "An update's retained results are incomplete")
    let version = if update > lag then update - lag else 0
    Published checkpoint description <- maybe (Left "A retained result names an unpublished version") Right (Map.lookup version versions)
    cycle' <- case drop (fromIntegral update) cycles of
        chosen : _ -> chosen (Loop.policy checkpoint)
        [] -> Left "A retained update has no cycle"
    tasks <- Loop.bindTasks description (Loop.tasks cycle')
    let definition = C.Definition (Loop.policy checkpoint) tasks
    case C.withCohort
        definition
        ( \cohort -> do
            let organized (index, request) = do
                    selectedTrajectory <- maybe (Left "A retained request has no trajectory") Right (Map.lookup request trajectories)
                    observed <- first show (C.record (C.members cohort !! index) selectedTrajectory)
                    pure (fromIntegral index, observed, selectedTrajectory)
            recorded <- traverse organized (zip [0 :: Int ..] requests)
            first show (R.finish definition cohort recorded)
        ) of
        Left problem -> Left (show problem)
        Right result -> result

proceed :: Resumed -> Journal.Journal -> IO (Either Error ())
proceed (Resumed started learned selected planned observed restarted@(Origin state _ _ _ _ _ _ _)) recorded =
    withCurrentDirectory started $ do
        Journal.append recorded (Entry.encode (Entry.Restarted observed))
        announce (object ["phase" .= ("resumed" :: String), "committed" .= [update | Update update <- Core.committed state]])
        if Core.committed state == Plan.updates planned then pure (Right ()) else begin learned selected planned restarted recorded

declarationOf :: (C.Grade grade) => Replay.Method grade -> RunOf grade -> IO (Either Error (Replay.Declaration grade))
declarationOf chosenMethod selected@(Run chosen lag _) = fmap (\(planned, Published _ description) -> Replay.Declaration chosen lag planned (instantiated selected) (scanl (+) 0 (counts selected)) description chosenMethod) <$> prepare chosenMethod selected

method :: Learning grade -> Replay.Method grade
method Grouping = Replay.Rewarded
method (Distilling _ teacher _) = Replay.Taught teacher

instantiated :: (C.Grade grade) => RunOf grade -> [String -> Either String (Loop.CycleOf grade)]
instantiated (Run chosen _ document) = [\policy -> Loop.instantiate (policy, L.tokenizer settings, L.behaviorBase settings, L.behaviorAssembly settings) declared | declared <- Workload.cycles document]
  where
    settings = Loop.settings chosen

counts :: RunOf grade -> [Natural]
counts (Run _ _ document) = [genericLength (Workload.tasks declared) | declared <- Workload.cycles document]

prepare :: (C.Grade grade) => Replay.Method grade -> RunOf grade -> IO (Either Error (Plan.Plan, Published))
prepare chosenMethod selected@(Run chosen lag document)
    | Left problem <- algorithmic chosenMethod (L.algorithm (Loop.settings chosen)) = pure (Left (Declaration problem))
    | Replay.Taught teacher <- chosenMethod, any (any ((/= Algorithm.teacherTemperature teacher) . Workload.temperature) . Workload.tasks) (Workload.cycles document) = pure (Left (Declaration "Every task must be sampled at the teacher's temperature"))
    | sharedInference /= sharedLearning = pure (Left (Declaration "Both numerical roles must explicitly select shared execution"))
    | sharedInference && lag > 0 = pure (Left (Declaration "Shared execution requires staleness zero"))
    | sharedInference, Left problem <- Joint.validate (sharing chosen) = pure (Left (Declaration problem))
    | otherwise = do
        description <- Policy.readDescription (Loop.checkpoint chosen </> "policy.json")
        let settings = Loop.settings chosen
            initial = Loop.Checkpoint (Loop.checkpoint chosen) (L.policy settings) (L.learner settings)
            sizes = counts selected
            members = [[Request (offset + index) | index <- genericTake size [0 ..]] | (offset, size) <- zip (scanl (+) 0 sizes) sizes]
            expected = (L.policy settings, L.tokenizer settings, L.behaviorBase settings, L.behaviorAssembly settings)
        pure $ do
            unless (Policy.bindings description == expected) (Left (Declaration "Initial policy description differs from the declared inference materialization"))
            mapM_ (first Declaration . ($ L.policy settings)) (instantiated selected)
            planned <- first (Declaration . show) (Plan.prepare lag [Declared requests (chunks (L.steps settings) requests) | requests <- members])
            pure (planned, Published initial description)
  where
    sharedInference = Loop.inferenceMode (Loop.backend chosen) == R.Shared
    sharedLearning = Loop.learningMode (Loop.backend chosen) == W.Shared

algorithmic :: Replay.Method grade -> L.Algorithm -> Either String ()
algorithmic Replay.Rewarded (L.Grpo _) = Right ()
algorithmic (Replay.Taught declared) (L.Opd chosen) | declared == chosen = Right ()
algorithmic _ _ = Left "The run's workload and its learning settings name different algorithms"

sharing :: Loop.Config -> (Worker.Worker, W.Worker, [[(String, String)]])
sharing chosen = (Loop.inferenceWorker chosen initial, Loop.updateWorker chosen (initial, 0), Loop.sessions (Loop.backend chosen))
  where
    settings = Loop.settings chosen
    initial = Loop.Checkpoint (Loop.checkpoint chosen) (L.policy settings) (L.learner settings)

restore :: Learning grade -> Map Natural (Map String L.Reading) -> IO ()
restore Grouping _ = pure ()
restore (Distilling _ _ readings) restored = modifyMVar_ readings (\_ -> pure restored)

begin :: (C.Grade grade) => Learning grade -> RunOf grade -> Plan.Plan -> Origin -> Journal.Journal -> IO (Either Error ())
begin learned selected@(Run chosen lag _) planned (Origin state commands versions next identities numbers restored retained) recorded = do
    restore learned restored
    let settings = Loop.settings chosen
        engine = Loop.backend chosen
        initial = Loop.Checkpoint (Loop.checkpoint chosen) (L.policy settings) (L.learner settings)
    counted <- newMVar numbers
    linked <- newMVar Map.empty
    prepared <- newMVar Nothing
    owner <- newMVar Nothing
    ended <- newEmptyMVar
    let recording = Recorder recorded (Loop.root chosen </> "transcripts") counted next linked prepared owner
        running :: Internal.Driver scope -> Owner.Runner -> IO (Either Error ())
        running collector updater = teaching recording (Loop.teacherMode engine) learned $ \present -> do
            void (Internal.reserve collector identities)
            let retainedByUpdate =
                    Map.filterWithKey (\update _ -> Update update `notElem` Core.committed state) $
                        Map.fromListWith
                            Map.union
                            [ (update, Map.singleton (Request request) (Logged.trajectory logged))
                            | (request, logged) <- Map.toList retained
                            , Just (Update update) <- [Plan.owner planned (Request request)]
                            ]
                pending0 =
                    Map.filterWithKey (\update _ -> Update update `notElem` Core.committed state) $
                        Map.fromListWith
                            (++)
                            [ (update, [Request request])
                            | (request, _) <- Map.toList retained
                            , Just (Update update) <- [Plan.owner planned (Request request)]
                            ]
                complete =
                    Map.fromList
                        [ (update, trajectories)
                        | (update, trajectories) <- Map.toList retainedByUpdate
                        , Just (Declared requests _) <- [Plan.declared planned (Update update)]
                        , all (`Map.member` trajectories) requests
                        ]
            batches0 <- forM (Map.toList complete) $ \(update, trajectories) -> do
                batch <- either (ioError . userError) pure (assemble (instantiated selected) versions planned lag update trajectories)
                box <- newMVar batch
                pure (update, box)
            shared <-
                Shared chosen lag planned (instantiated selected) (scanl (+) 0 (counts selected)) recording
                    <$> newMVar state
                    <*> newMVar versions
                    <*> newMVar (Map.fromList batches0)
                    <*> pure retainedByUpdate
                    <*> newMVar pending0
                    <*> newChan
                    <*> newChan
                    <*> pure ended
                    <*> newMVar Nothing
                    <*> pure collector
                    <*> pure updater
                    <*> pure learned
                    <*> pure present
            execute shared commands
    if Loop.inferenceMode engine == R.Shared
        then recovering ended $ either (Left . Learning) id <$> Joint.withRecordedShared (sharing chosen) (sharedTranscript recording) (\pool updater -> R.withDriver (\(Internal.Driver gate counter _ _) -> running (Internal.Driver gate counter (Just pool) Nothing) updater))
        else recovering ended $ do
            outcome <- R.withRecordedDriver (Loop.inferenceMode engine) (Loop.inferenceWorker chosen initial, Loop.sessions engine) (inferenceTranscript recording) $ \collector -> do
                owned <- Owner.withRecordedRunner (Loop.learningMode engine) (Loop.updateWorker chosen (initial, 0)) (learnerTranscript recording (Loop.learningMode engine)) (running collector)
                pure (either (Left . Learning) id owned)
            pure (either (Left . Rollout) id outcome)

teaching :: Recorder -> W.Mode -> Learning grade -> (Scorer grade -> IO (Either Error ())) -> IO (Either Error ())
teaching _ _ Grouping continue = continue Absent
teaching recording W.Resident (Distilling worker _ _) continue = do
    number <- reserve recording Entry.Teacher 0
    opened <- transcribe recording number
    hosted <- Hosted.withResident worker 0 opened $ \owner -> Right <$> continue (Present (\request binding call -> taught recording (request, binding, number) >> Hosted.run owner call))
    pure (either (Left . Teaching . show) id hosted)
teaching recording _ (Distilling worker _ _) continue = continue (Present single)
  where
    single request binding call = do
        number <- reserve recording Entry.Teacher 0
        opened <- transcribe recording number
        taught recording (request, binding, number)
        Scoring.run worker opened call

taught :: Recorder -> (Natural, V.Binding, Natural) -> IO ()
taught recording (request, binding, number) = Journal.append (journal recording) (Entry.encode (Entry.Taught request binding number))

-- A cleanup that fails after the run has recorded its own failure must not replace it, or the report loses the update number and the cause the run was ending for; a cleanup failure on a run that recorded nothing is still the report.
recovering :: MVar (Either Error ()) -> IO (Either Error ()) -> IO (Either Error ())
recovering recorded action = do
    tried <- try action
    case tried of
        Right (Right ()) -> pure (Right ())
        Right (Left problem) -> prefer (Left problem)
        Left problem
            | Just cancelled <- fromException problem -> throwIO (cancelled :: SomeAsyncException)
            | otherwise -> prefer (Left (Crashed (show problem)))
  where
    prefer fallback = do
        already <- tryReadMVar recorded
        pure (case already of Just (Left problem) -> Left problem; _ -> fallback)

reserve :: Recorder -> Entry.Role -> Natural -> IO Natural
reserve recording role slot = do
    number <- modifyMVar (numbers recording) (\next -> pure (next + 1, next))
    Journal.append (journal recording) (Entry.encode (Entry.Reserved number role slot (epoch recording)))
    pure number

transcribe :: Recorder -> Natural -> IO Transcript.Transcript
transcribe recording number = Journal.transcript (journal recording) (transcripts recording </> (show number ++ ".jsonl")) (Entry.encode . Entry.Finished number)

inferenceTranscript :: Recorder -> Natural -> IO Transcript.Transcript
inferenceTranscript recording slot = do
    number <- reserve recording Entry.Inference slot
    modifyMVar_ (processOf recording) (pure . Map.insert slot number)
    transcribe recording number

sharedTranscript :: Recorder -> IO Transcript.Transcript
sharedTranscript recording = do
    number <- reserve recording Entry.Shared 0
    modifyMVar_ (processOf recording) (pure . Map.insert 0 number)
    modifyMVar_ (owning recording) (const (pure (Just number)))
    transcribe recording number

learnerTranscript :: Recorder -> W.Mode -> IO Transcript.Transcript
learnerTranscript recording mode = case mode of
    W.Resident -> do
        number <- reserve recording Entry.Learner 0
        modifyMVar_ (owning recording) (const (pure (Just number)))
        transcribe recording number
    _ -> modifyMVar (launching recording) (maybe (ioError (userError "A learner process was launched without its transcript")) (\opened -> pure (Nothing, opened)))

learnerProcess :: Recorder -> W.Mode -> IO Natural
learnerProcess recording mode = case mode of
    W.Process -> do
        number <- reserve recording Entry.Learner 0
        opened <- transcribe recording number
        modifyMVar_ (launching recording) (const (pure (Just opened)))
        pure number
    _ -> readMVar (owning recording) >>= maybe (ioError (userError "The resident learner owner was never reserved")) pure

execute :: (C.Grade grade) => Shared scope grade -> [Command] -> IO (Either Error ())
execute shared initial =
    bracket (worker (forever (readChan (cohorts shared) >>= guarded shared . collect shared))) stop $ \_ ->
        bracket (worker (forever (readChan (updates shared) >>= guarded shared . learn shared))) stop $ \_ -> do
            guarded shared $ do
                forM_ (genericTake sessions [0 ..]) $ \slot -> do
                    Journal.append (journal (recorder shared)) (Entry.encode (Entry.Opened slot (epoch (recorder shared))))
                    void (transition shared (Connected (Worker slot) (Epoch (epoch (recorder shared)))))
                route shared initial
                finish shared
            readMVar (finished shared)
  where
    sessions = fromIntegral (length (Loop.sessions (Loop.backend (config shared)))) :: Natural
    worker action = do
        exited <- newEmptyMVar
        thread <- forkFinally action (\outcome -> either (fail' shared . Crashed . show) pure outcome `finally` putMVar exited ())
        pure (thread, exited)
    stop (thread, exited) = killThread thread >> readMVar exited

guarded :: Shared scope grade -> IO () -> IO ()
guarded shared action = do
    outcome <- try action
    case outcome of
        Right () -> pure ()
        Left problem
            | Just cancelled <- fromException problem -> throwIO (cancelled :: SomeAsyncException)
            | otherwise -> fail' shared (Crashed (show problem))

finish :: Shared scope grade -> IO ()
finish shared = modifyMVar_ (invoked shared) $ \current -> do
    state <- readMVar (core shared)
    when (Core.committed state == Plan.updates (plan shared)) (void (tryPutMVar (finished shared) (Right ())))
    pure current

-- The core reports an attempt in flight, but only the runtime knows whether its worker may have run, which is what leaves the attempt's effects unknown; the index names that update, which at a positive staleness may not be the update the failure came from. The marker, the failure it selects and the commit that clears it share one lock, so a failure is never classified against an update that has not started its learner, nor against one that has already committed.
fail' :: Shared scope grade -> Error -> IO ()
fail' shared problem = modifyMVar_ (invoked shared) $ \current -> do
    void (tryPutMVar (finished shared) (Left (maybe problem (`Unresolved` problem) current)))
    pure current

-- Invoking the learner excludes recording a failure: whichever takes the lock first makes the other's classification true, so the worker runs before the failure is recorded or it never runs at all.
start :: Shared scope grade -> Natural -> IO Bool
start shared update = modifyMVar (invoked shared) $ \current -> do
    ended <- tryReadMVar (finished shared)
    pure (if isJust ended then (current, False) else (Just update, True))

transition :: Shared scope grade -> Event -> IO [Command]
transition shared event = do
    returned <- modifyMVar (core shared) $ \state -> case Core.step state event of
        Left problem -> pure (state, Left problem)
        Right (next, commands) -> do
            Journal.append (journal (recorder shared)) (Entry.encode (Entry.Happened (Entry.claim event)))
            pure (next, Right commands)
    case returned of
        Left problem -> ioError (userError ("Event core refused " ++ show event ++ ": " ++ show problem))
        Right commands -> do
            route shared commands
            pure commands

route :: Shared scope grade -> [Command] -> IO ()
route shared = mapM_ (routed shared)

routed :: Shared scope grade -> Command -> IO ()
routed shared issued = case issued of
    Dispatch request (Version version) ->
        case Plan.owner (plan shared) request of
            Nothing -> ioError (userError "Dispatched request has no owning update")
            Just (Update update) -> do
                let expected = maybe [] Plan.members (Plan.declared (plan shared) (Update update))
                complete <- modifyMVar (pending shared) $ \waiting -> do
                    let collected = Map.findWithDefault [] update waiting ++ [request]
                    pure (if length collected == length expected then (Map.delete update waiting, True) else (Map.insert update collected waiting, False))
                when complete (writeChan (cohorts shared) (update, version))
    Send (Update update) attempt -> writeChan (updates shared) (update, attempt)
    _ -> pure ()

collect :: (C.Grade grade) => Shared scope grade -> (Natural, Natural) -> IO ()
collect shared (update, version) = do
    let kept = Map.findWithDefault Map.empty update (retained shared)
    if Map.null kept then collectAll shared (update, version) else collectPartial shared (update, version) kept

observerFor :: (C.Grade grade) => Shared scope grade -> Natural -> IORef (Map Int Natural) -> Natural -> [C.TaskOf grade] -> R.Observer
observerFor shared update slots offset tasks = R.Observer dispatched checked
  where
    dispatched slot requests = do
        number <- maybe (ioError (userError "Requests were dispatched to a slot without a process")) pure . Map.lookup slot =<< readMVar (processOf (recorder shared))
        forM_ requests $ \(index, binding) -> do
            atomicModifyIORef' slots (\held -> (Map.insert (fromIntegral index) slot held, ()))
            Journal.append (journal (recorder shared)) (Entry.encode (Entry.Dispatched (offset + index) slot (epoch (recorder shared)) binding number))
        forM_ requests $ \(index, _) -> void (transition shared (Started (Worker slot) (Epoch (epoch (recorder shared))) (Request (offset + index))))
    checked index admitted = do
        slot <- maybe (ioError (userError "Checked result was never dispatched")) pure . Map.lookup (fromIntegral index) =<< readIORef slots
        let request = offset + index
            digest = Trajectory.digest admitted
        Journal.append (journal (recorder shared)) (Entry.encode (Entry.Stored request (Trajectory.binding admitted) digest))
        result <- completed shared (update, C.name (tasks !! fromIntegral index)) request admitted digest
        void (transition shared (Completed (Worker slot) (Epoch (epoch (recorder shared))) (Request request) result))

collectAll :: (C.Grade grade) => Shared scope grade -> (Natural, Natural) -> IO ()
collectAll shared (update, version) = do
    Published checkpoint description <- (Map.! version) <$> readMVar (published shared)
    started <- getMonotonicTime
    slots <- newIORef Map.empty
    cycle' <- either (ioError . userError) pure ((cycles shared !! fromIntegral update) (Loop.policy checkpoint))
    tasks <- either (ioError . userError) pure (Loop.bindTasks description (Loop.tasks cycle'))
    let chosen = config shared
        offset = offsets shared !! fromIntegral update
        options = R.Options {R.worker = Loop.inferenceWorker chosen checkpoint, R.mode = Loop.inferenceMode (Loop.backend chosen), R.sessions = Loop.sessions (Loop.backend chosen), R.definition = C.Definition (Loop.policy checkpoint) tasks, R.order = Loop.order cycle', R.delivery = Loop.delivery cycle', R.reference = Loop.scoring chosen checkpoint}
        observer = observerFor shared update slots offset tasks
    generated <- R.runObserved (driver shared) observer options
    case generated of
        Left problem -> fail' shared (Rollout problem)
        Right batch -> do
            interval shared ("rollout", update) started
            box <- modifyMVar (batches shared) $ \held -> case Map.lookup update held of
                Just existing -> pure (held, existing)
                Nothing -> newEmptyMVar >>= \fresh -> pure (Map.insert update fresh held, fresh)
            putMVar box batch

collectPartial :: (C.Grade grade) => Shared scope grade -> (Natural, Natural) -> Map Request Trajectory -> IO ()
collectPartial shared (update, version) kept = do
    versions <- readMVar (published shared)
    let Published checkpoint description = versions Map.! version
    started <- getMonotonicTime
    slots <- newIORef Map.empty
    cycle' <- either (ioError . userError) pure ((cycles shared !! fromIntegral update) (Loop.policy checkpoint))
    tasks <- either (ioError . userError) pure (Loop.bindTasks description (Loop.tasks cycle'))
    let chosen = config shared
        offset = offsets shared !! fromIntegral update
        positions = [index | index <- Loop.order cycle', Map.notMember (Request (offset + index)) kept]
        retained = [(request - offset, trajectory) | (Request request, trajectory) <- Map.toList kept, request >= offset]
        observer = observerFor shared update slots offset tasks
    when (null positions) (ioError (userError "A collection has no missing requests"))
    let options = R.Options {R.worker = Loop.inferenceWorker chosen checkpoint, R.mode = Loop.inferenceMode (Loop.backend chosen), R.sessions = Loop.sessions (Loop.backend chosen), R.definition = C.Definition (Loop.policy checkpoint) tasks, R.order = Loop.order cycle', R.delivery = Loop.delivery cycle', R.reference = Loop.scoring chosen checkpoint}
    generated <- R.runSelected (driver shared) observer options positions retained
    case generated of
        Left problem -> fail' shared (Rollout problem)
        Right batch -> do
            interval shared ("rollout", update) started
            box <- modifyMVar (batches shared) $ \held -> case Map.lookup update held of
                Just existing -> pure (held, existing)
                Nothing -> newEmptyMVar >>= \fresh -> pure (Map.insert update fresh held, fresh)
            putMVar box batch

completed :: Shared scope grade -> (Natural, String) -> Natural -> Trajectory -> String -> IO String
completed shared (update, named) request admitted digest = case (learning shared, scorer shared) of
    (Grouping, _) -> pure digest
    (Distilling _ declared readings, Present score) -> do
        let failed :: Either String value -> IO value
            failed = either (\problem -> fail' shared (Teaching problem) >> ioError (userError problem)) pure
        planned <- failed (Teacher.prepare declared (Inference.sampled admitted))
        ordinal <- Internal.reserve (driver shared) 1
        let binding = V.ordinal ordinal
        call <- failed (first show (Score.bind binding planned))
        scored <- score request binding call >>= failed . first show
        reading <- failed (Teacher.reading scored)
        let result = Teacher.joined digest reading
        Journal.append (journal (recorder shared)) (Entry.encode (Entry.Read request binding result))
        modifyMVar_ readings (pure . Map.insertWith Map.union update (Map.singleton named reading))
        pure result

planning :: Shared scope grade -> L.Settings -> Natural -> R.BatchOf scope grade -> IO (Either L.Error (L.PlanOf scope grade))
planning shared settings update batch = case learning shared of
    Grouping -> pure (L.prepare settings batch)
    Distilling _ _ readings -> (\held -> L.distilled settings (Map.findWithDefault Map.empty update held) batch) <$> readMVar readings

forget :: Shared scope grade -> Natural -> IO ()
forget shared update = case learning shared of
    Grouping -> pure ()
    Distilling _ _ readings -> modifyMVar_ readings (pure . Map.delete update)

learn :: Shared scope grade -> (Natural, Attempt) -> IO ()
learn shared (update, attempt@(Attempt counter)) = do
    box <- modifyMVar (batches shared) $ \held -> case Map.lookup update held of
        Just existing -> pure (held, existing)
        Nothing -> newEmptyMVar >>= \fresh -> pure (Map.insert update fresh held, fresh)
    batch <- readMVar box
    versions <- readMVar (published shared)
    let version = if update > staleness shared then update - staleness shared else 0
        Published current description = versions Map.! update
        Published behavior _ = versions Map.! version
        chosen = config shared
        settings = (Loop.settings chosen) {L.policy = Loop.policy current, L.learner = Loop.learner current, L.schedule = L.Schedule update (staleness shared) version (Loop.policy behavior)}
    started <- getMonotonicTime
    prepared <- planning shared settings update batch
    case prepared of
        Left problem -> fail' shared (Admission problem)
        Right planned -> do
            ordinal <- Internal.reserve (driver shared) 1
            let binding = V.ordinal ordinal
                staging = Loop.stagedName ordinal
            number <- learnerProcess (recorder shared) (Loop.learningMode (Loop.backend chosen))
            Journal.append (journal (recorder shared)) (Entry.encode (Entry.Attempted update counter binding number))
            case W.prepare binding planned of
                Left problem -> fail' shared (Learning problem)
                Right call -> do
                    forwarded <- newIORef 0
                    opened <- newIORef Nothing
                    let hooks = W.Hooks (ready attempt) (replying attempt forwarded opened)
                        paths = Resident.Paths (Loop.directory current) (Loop.root chosen </> staging)
                    attempting <- start shared update
                    when attempting $ do
                        executed <- Owner.run (runner shared) paths (W.hooked hooks call)
                        case executed of
                            Left problem -> fail' shared (Learning problem)
                            Right observed -> do
                                interval shared ("learner", update) started
                                let produced = Observation.report observed
                                close attempt forwarded (S.completions (P.stream produced))
                                Journal.append (journal (recorder shared)) (Entry.encode (Entry.Verified update counter (P.learner produced)))
                                commands <- transition shared (Staged (Update update) attempt (P.adapter produced))
                                publish shared (update, attempt, ordinal) (description, produced) commands
  where
    ready current stream = do
        void (transition shared (Ready (Update update) current (S.exchange stream) (S.identity stream) (S.opening stream)))
        pure (Right ())
    replying current forwarded opened stream reply = do
        close current forwarded (S.completions stream)
        let index = S.replyStep reply
        previous <- readIORef opened
        when (previous /= Just index) $ do
            commands <- transition shared (Current (Update update) current index (S.replyState reply))
            unless (Open (Update update) current index (S.replyState reply) `elem` commands) (ioError (userError "The event core did not open the reported step"))
            writeIORef opened (Just index)
        state <- readMVar (core shared)
        pure (either (Left . show) Right (Core.authorize state (Update update) current index))
    close current forwarded closed = do
        count <- readIORef forwarded
        forM_ (drop count closed) $ \done -> void (transition shared (Applied (Update update) current done))
        writeIORef forwarded (length closed)

publish :: Shared scope grade -> (Natural, Attempt, Natural) -> (Policy.Description, P.Result) -> [Command] -> IO ()
publish shared (update, attempt, ordinal) (description, produced) commands = do
    unless (any recording commands) (ioError (userError "The event core did not ask to record the staged update"))
    successor <- either (ioError . userError) pure (Policy.successor (P.adapter produced) description)
    let chosen = config shared
        staging = Loop.stagedName ordinal
        name = "generation" ++ show (update + 1)
    Policy.stageDescription (Loop.root chosen </> staging </> "policy.json") successor
    recorded <- transition shared (Recorded (Update update) attempt)
    unless (Commit (Update update) attempt `elem` recorded) (ioError (userError "The event core did not commit the recorded update"))
    receipt <- Store.publishCheckpoint (Loop.publication chosen) (Store.Location (Loop.root chosen) (Char.pack staging) (Char.pack name))
    let checkpoint = Loop.Checkpoint (Loop.root chosen </> name) (P.adapter produced) (P.learner produced)
    modifyMVar_ (published shared) (pure . Map.insert (update + 1) (Published checkpoint successor))
    announce (object ["phase" .= ("published" :: String), "update" .= update, "version" .= (update + 1), "checkpoint" .= Loop.directory checkpoint, "policy" .= Loop.policy checkpoint, "learner" .= Loop.learner checkpoint, "publication" .= Store.methodName (Store.method receipt)])
    modifyMVar_ (invoked shared) $ \_ -> do
        void (transition shared (Committed (Update update) attempt))
        pure Nothing
    modifyMVar_ (batches shared) (pure . Map.delete update)
    forget shared update
    finish shared
  where
    recording (Record (Update target) current _) = target == update && current == attempt
    recording _ = False

interval :: Shared scope grade -> (Text, Natural) -> Double -> IO ()
interval shared (role, update) started = do
    ended <- getMonotonicTime
    Journal.append (journal (recorder shared)) (Entry.encode (Entry.Elapsed role update started ended))

announce :: Value -> IO ()
announce value = Transcript.live (Lazy.toStrict (encode value))

chunks :: Natural -> [value] -> [[value]]
chunks count = go (fromIntegral count)
  where
    go :: Int -> [value] -> [[value]]
    go 0 _ = []
    go remaining rest = let size = (length rest + remaining - 1) `div` remaining in take size rest : go (remaining - 1) (drop size rest)
