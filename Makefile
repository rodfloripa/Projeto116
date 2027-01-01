.PHONY: gh-setup trigger-dbx clean

REPO ?= rodfloripa/Projeto116
GH_ENV ?= databricks-prod
WORKFLOW ?= titanic-pyspark-mlops.yml

gh-setup:
	$(MAKE) -C pyspark_mlops gh-mlops-setup REPO=$(REPO) GH_ENV=$(GH_ENV)

trigger-dbx:
	gh workflow run $(WORKFLOW) -R $(REPO) -f wait_for_completion=true

clean:
	rm -rf pyspark_mlops/artifacts __pycache__ pyspark_mlops/__pycache__ pyspark_mlops/src/__pycache__ job.json /tmp/job.json /tmp/databricks_job_resolved.json

.PHONY: smoke logs
smoke:
	gh workflow run $(WORKFLOW) -R $(REPO) -f wait_for_completion=true
	@sleep 5
	@RUN_ID=$$(gh run list -R $(REPO) --workflow=$(WORKFLOW) -L 1 --json databaseId -q '.[0].databaseId'); \
	echo "RUN_ID=$$RUN_ID"; \
	gh run watch "$$RUN_ID" -R $(REPO) --exit-status || gh run view "$$RUN_ID" -R $(REPO) --log-failed

logs:
	@RUN_ID=$$(gh run list -R $(REPO) --workflow=$(WORKFLOW) -L 1 --json databaseId -q '.[0].databaseId'); \
	echo "RUN_ID=$$RUN_ID"; \
	gh run view "$$RUN_ID" -R $(REPO) --log-failed | tail -n 120
