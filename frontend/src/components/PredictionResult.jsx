function PredictionResult({ prediction, onReset }) {
  const isAI = prediction.label === 'AI-generated'

  return (
    <div className="prediction-result">

      <div className="result-summary" role="status">
        <p className="result-heading">
          Predicted classification
        </p>

        <h2 className={isAI ? 'result-ai' : 'result-real'}>
          {prediction.label}
        </h2>
      </div>

      <div className="score-container">

        <div className="score-header">
          <span>AI score (0 to 1)</span>

          <strong>
            {prediction.ai_score.toFixed(4)}
          </strong>
        </div>

        <div className="score-track" aria-hidden="true">
          <div
            className={`score-fill ${
              isAI ? 'score-ai' : 'score-real'
            }`}
            style={{
              width: `${prediction.ai_score * 100}%`
            }}
          />
        </div>

        <div className="score-labels">
          <span>0.00 — Real</span>
          <span>1.00 — AI-generated</span>
        </div>

        <p className="score-explanation">
          Higher scores indicate a stronger model prediction
          toward the AI-generated class.
        </p>

      </div>

      <div className="result-disclaimer">
        <span
          className="material-symbols-outlined"
          aria-hidden="true"
        >
          info
        </span>

        <p>
          AI detection is not always accurate. The AI score
          is not a guaranteed probability of authenticity.
          Results should not be considered definitive proof.
        </p>
      </div>

      <button
        type="button"
        className="primary-button"
        onClick={onReset}
      >
        Analyze Another Image
      </button>

    </div>
  )
}

export default PredictionResult