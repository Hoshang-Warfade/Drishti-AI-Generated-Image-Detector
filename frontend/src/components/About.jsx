function About() {
  return (
    <section className="about-section">
      <div className="about-content">
        <h2>About</h2>

        <p>
          Drishti uses a trained machine learning model to
          identify potentially AI-generated images. Detailed
          model information is available through the{' '}
          <a
            href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>.
        </p>
      </div>
    </section>
  )
}

export default About