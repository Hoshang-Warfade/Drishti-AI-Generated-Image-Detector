import Header from './components/Header'
import Hero from './components/Hero'
import ImageDetector from './components/ImageDetector'
import HowItWorks from './components/HowItWorks'
import About from './components/About'
import Footer from './components/Footer'
import './App.css'
import { useEffect } from 'react'

function App() {

  useEffect(() => {
    function preventFileDrop(event) {
      if (event.dataTransfer.types.includes('Files')) {
        event.preventDefault()
      }
    }

    window.addEventListener('dragover', preventFileDrop)
    window.addEventListener('drop', preventFileDrop)

    return () => {
      window.removeEventListener('dragover', preventFileDrop)
      window.removeEventListener('drop', preventFileDrop)
    }
  }, [])
  return (
    <div id="top">
      <Header />

      <main>
        <section id="detector" className="detector-section">
          <Hero />
          <ImageDetector />
        </section>

        <HowItWorks />
        <About />
      </main>

      <Footer />
    </div>
  )
}

export default App