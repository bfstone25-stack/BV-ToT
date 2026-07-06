pipeline {
  agent any
  stages {
    stage("Checkout") {
      steps { echo "Building ${env.JOB_NAME} @ ${env.GIT_BRANCH}" }
    }
    stage("Smoke Test") {
      steps {
        sh label: "python syntax check", script: '
          n=$(find . -name "*.py" -not -path "*/.git/*" | wc -l)
          echo "python files: $n"
          find . -name "*.py" -not -path "*/.git/*" | head -80 | while read f; do
            python3 -m py_compile "$f" || exit 1
          done
          echo "SMOKE PASSED"
        '
      }
    }
    stage("Report") {
      steps { echo "Full promote to k8s-cloud handled by host ci_runner (has git creds)" }
    }
  }
  post {
    success { echo "✓ CI green" }
    failure { echo "✗ CI red - promote blocked" }
  }
}
