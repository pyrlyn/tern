package ci

import (
	"github.com/pyrlyn/ci/pipeline"
	shared "github.com/pyrlyn/ci/steps"
)

// Called by ci.yml after the format check, on pull requests and pushes to main.
workflows: sonar: {
	name: "SonarQube Cloud"
	on: workflow_call: secrets: SONAR_TOKEN: required: false // empty for forks, where the scan is skipped
	permissions: contents: "read"
	concurrency: {
		group:                "sonar-${{ github.ref }}"
		"cancel-in-progress": true
	}
	jobs: sonar: {
		if:                "github.repository == 'pyrlyn/tern' && github.actor != 'dependabot[bot]' && (github.event_name != 'pull_request' || (github.event.pull_request.head.repo.full_name == github.repository && github.event.pull_request.user.login != 'dependabot[bot]'))"
		"runs-on":         "ubuntu-24.04"
		"timeout-minutes": 15
		permissions: {
			contents: "read"
			actions:  "write" // stop the run when this job fails
		}
		steps: [{
			uses: shared.#Actions.checkout.ref
			with: {
				"fetch-depth":         0
				"persist-credentials": false
			}
		}, {
			name: "Run the Python tests and collect coverage"
			run: """
				python3 -m venv "$RUNNER_TEMP/coverage-venv"
				python="$RUNNER_TEMP/coverage-venv/bin/python"
				"$python" -m pip install --quiet --disable-pip-version-check numpy==2.5.3 coverage==7.10.6
				"$python" -m coverage run -m unittest discover tools
				"$python" -m coverage run --append -m unittest discover bench
				"$python" -m coverage report --show-missing
				"$python" -m coverage xml
				"""
		}, {
			name: "SonarQube Cloud analysis"
			uses: shared.#Actions.sonar.ref
			env: SONAR_TOKEN: "${{ secrets.SONAR_TOKEN }}"
		}, {
			if:   "failure()"
			uses: pipeline.#Uses.stopRun
		}]
	}
}
