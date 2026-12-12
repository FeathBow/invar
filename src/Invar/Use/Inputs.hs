module Invar.Use.Inputs (Error (..), domain, ungraded) where

import Control.Monad (unless)
import Data.Aeson (encode)
import Data.ByteString.Char8 qualified as Bytes
import Data.ByteString.Lazy qualified as Lazy
import Data.List.NonEmpty qualified as NonEmpty
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Set qualified as Set
import Invar.Cohort qualified as Cohort
import Invar.Spec.Domain qualified as D
import Invar.Spec.Value (Value)
import Invar.Workload qualified as Workload
import Numeric.Natural (Natural)

data Error = EmptyWorkload | InconsistentQuestion String | RepeatedSeed String Integer
    deriving (Eq, Show)

domain :: String -> (Workload.TaskOf grade -> Map String (Value Natural)) -> Workload.DocumentOf grade -> Either Error D.Domain
domain name parameters document = do
    let tasks = [(D.Key cohort (Workload.name task), task) | (cohort, declaredCycle) <- zip [0 ..] (Workload.cycles document), task <- Workload.tasks declaredCycle]
    validate parameters (map snd tasks)
    inputs <- maybe (Left EmptyWorkload) Right (NonEmpty.nonEmpty (map input tasks))
    pure (D.Domain name (Bytes.pack (Workload.digest document) <> Bytes.pack "\n" <> Lazy.toStrict (encode (Workload.value document))) "Exact prompt; equal declared seeds within prompt; equal prompts" inputs)
  where
    input (key, task) = D.Input key (Workload.prompt task) (Workload.prompt task) (Workload.tokens task) (Workload.temperature task) (Workload.seed task) (parameters task)

ungraded :: Workload.DocumentOf Cohort.Ungraded -> Either Error D.Domain
ungraded = domain "ungraded workload" (const Map.empty)

validate :: (Workload.TaskOf grade -> Map String (Value Natural)) -> [Workload.TaskOf grade] -> Either Error ()
validate parameters = visit Map.empty Set.empty
  where
    visit _ _ [] = Right ()
    visit known trials (item : remaining) = do
        let prompt = Workload.prompt item
            trial = (prompt, Workload.seed item)
            protocol = (Workload.tokens item, Workload.temperature item, parameters item)
        unless (maybe True (== protocol) (Map.lookup prompt known)) (Left (InconsistentQuestion prompt))
        unless (Set.notMember trial trials) (Left (RepeatedSeed prompt (Workload.seed item)))
        visit (Map.insert prompt protocol known) (Set.insert trial trials) remaining
