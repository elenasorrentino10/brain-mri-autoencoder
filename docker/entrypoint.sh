#!/bin/sh
# SageMaker starts training containers with "train" and endpoints with "serve".
set -e
case "$1" in
  train) shift; exec brainrecon train --sagemaker "$@" ;;
  serve) shift; exec brainrecon serve "$@" ;;
  *)     exec brainrecon "$@" ;;
esac
