const steps = [
  {
    icon: 'upload_file',
    title: 'Upload an image',
    description:
      'Drag and drop a photo or choose a JPEG, PNG, or WebP file.'
  },
  {
    icon: 'auto_awesome',
    title: 'Let the AI analyze it',
    description:
      'The model evaluates your image and computes a score.'
  },
  {
    icon: 'task_alt',
    title: 'View your result',
    description:
      'See a Real or AI-generated label with an AI score between 0 and 1.'
  }
]

function HowItWorks() {
  return (
    <section id="how-it-works" className="how-it-works">
      <div className="section-container">

        <div className="section-heading">
          <h2>How it works</h2>
          <p>Check any image in three simple steps.</p>
        </div>

        <div className="steps-grid">
          {steps.map((step) => (
            <article className="step-card" key={step.title}>
              <div className="step-icon">
                <span
                  className="material-symbols-outlined"
                  aria-hidden="true"
                >
                  {step.icon}
                </span>
              </div>

              <div className="step-content">
                <h3>{step.title}</h3>
                <p>{step.description}</p>
              </div>
            </article>
          ))}
        </div>

      </div>
    </section>
  )
}

export default HowItWorks