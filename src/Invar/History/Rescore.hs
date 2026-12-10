{-# LANGUAGE OverloadedStrings #-}

module Invar.History.Rescore (Entry (..), manifest, admit) where

import Control.Monad (unless)
import Crypto.Hash.SHA256 qualified as SHA256
import Data.Aeson (eitherDecodeStrict, withObject, (.:))
import Data.Aeson.Types (parseEither)
import Data.Bifunctor (first)
import Data.ByteString (ByteString)
import Data.Text (Text)
import Invar.Artifact qualified as Artifact
import Invar.Infer.Observation qualified as Inference
import Invar.Json qualified as Json
import Invar.Paths qualified as Paths
import Invar.Policy qualified as Policy
import Invar.Score qualified as Score
import Invar.Spec.Invocation qualified as V
import Numeric.Natural (Natural)
import System.FilePath (takeDirectory, (</>))

data Entry = Entry {generation :: Natural, sample :: String, binding :: V.Binding, exitCode :: Int, logPath :: FilePath}
    deriving (Eq, Show)

manifest :: FilePath -> ByteString -> Either String [Entry]
manifest location encoded = eitherDecodeStrict encoded >>= parseEither (withObject "rescore manifest" document)
  where
    document fields = do
        Json.fields ["format", "scores"] fields
        format <- fields .: "format"
        unless (format == ("invar-history-rescores-v1" :: String)) (fail "Expected an invar-history-rescores-v1 manifest")
        fields .: "scores" >>= traverse (withObject "rescore" entry)
    entry fields = do
        Json.fields ["generation", "sample", "call", "attempt", "instance", "exit_code", "log"] fields
        bound <- V.Binding . V.CallId <$> fields .: "call" <*> (V.AttemptId <$> fields .: "attempt") <*> (V.Instance <$> fields .: "instance")
        selected <- fields .: "generation"
        unless (selected >= 1) (fail "A rescore must name a positive generation")
        Entry selected <$> fields .: "sample" <*> pure bound <*> fields .: "exit_code" <*> ((takeDirectory location </>) <$> fields .: "log")

admit :: Paths.Side -> String -> Inference.Report -> Text -> Entry -> ByteString -> Either String Paths.Rescore
admit engine policy source label entry encoded = do
    let identity = (policy, Paths.sideTokenizer engine, Paths.sideBase engine, Paths.sideAssembly engine)
    description <- Policy.describe (Paths.sideModel engine, Paths.sideRevision engine) identity
    planned <- first show (Score.prepare (Inference.source source) (Score.Target identity (Just description)))
    call <- first show (Score.bind (binding entry) planned)
    report <- first show (Score.admit call (exitCode entry) encoded)
    let V.Binding (V.CallId call') (V.AttemptId attempt) (V.Instance instance') = binding entry
        execution = Paths.Execution call' attempt instance' (Artifact.hex (SHA256.hash encoded))
    pure (Paths.Rescore label description (Score.probabilityWords report) execution)
