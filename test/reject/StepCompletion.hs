{-# LANGUAGE GHC2021 #-}
{-# LANGUAGE Safe #-}

-- Reject: [GHC-01928]
module StepCompletion (forged) where

import Invar.Async.Completion (Completion (..))

forged :: Completion
forged = Completion undefined undefined undefined undefined undefined undefined
