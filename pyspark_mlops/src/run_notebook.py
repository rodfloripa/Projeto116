# Databricks notebook source
import os
import sys

_BASE_DIR = "/Workspace/Projeto116/pyspark_mlops"
_SRC_DIR = os.path.join(_BASE_DIR, "src")
_LOCAL_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) if "__file__" in globals() else _BASE_DIR

for _p in (_BASE_DIR, _SRC_DIR, _LOCAL_BASE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_spark import run

dbutils.widgets.text("config_path", "/Workspace/Projeto116/pyspark_mlops/config.yaml", "config_path")
cfg_path = dbutils.widgets.get("config_path")
run(cfg_path)
