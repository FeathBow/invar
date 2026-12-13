module Invar.Use.Runs (Entry (..), encode, decode) where

import Crypto.Hash.SHA256 qualified as SHA256
import Data.Aeson (Value, eitherDecodeStrict, parseJSON, toJSON)
import Data.Aeson.Types (parseEither)
import Data.ByteString (ByteString)
import Invar.Artifact qualified as Artifact
import Invar.Spec.Domain (Key (..))

data Entry = Entry Key [String] [[String]]
    deriving (Eq, Show)

digest :: ByteString -> String
digest = Artifact.hex . SHA256.hash

encode :: ByteString -> [Entry] -> Value
encode contract = toJSON . map row
  where
    expected = digest contract
    row (Entry (Key cohortIndex name) paired repeated) = (cohortIndex, name, paired, repeated, expected)

-- Every entry is checked before the caller reads a referenced log.
decode :: ByteString -> ByteString -> Either String [Entry]
decode contract bytes = do
    rows <- eitherDecodeStrict bytes :: Either String [[Value]]
    traverse row (zip [0 :: Int ..] rows)
  where
    expected = digest contract
    row (index, fields) = case fields of
        cohortIndex : name : rest -> do
            key <- Key <$> parseEither parseJSON cohortIndex <*> parseEither parseJSON name
            let problem reason = Left (location index ++ " " ++ show key ++ ": " ++ reason)
            case rest of
                [paired, repeated, recorded] -> do
                    case parseEither parseJSON recorded of
                        Left _ -> problem "invalid contract_sha256"
                        Right actual | actual /= expected -> problem "contract_sha256 does not match the supplied contract bytes"
                        Right _ -> pure ()
                    Entry key <$> parseEither parseJSON paired <*> parseEither parseJSON repeated
                _ : _ | length rest < 3 -> problem "missing contract_sha256"
                _ -> problem "expected paired arguments, repeated arguments and contract_sha256"
        _ -> Left (location index ++ ": expected a cohort and input key")
    location index = "runs[" ++ show index ++ "]"
