const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || '/api'
).replace(/\/+$/, '')

const ERROR_MESSAGES = {
  400: 'Invalid image. Please select a supported image.',
  413: 'Image or request exceeds the maximum upload size.',
  422: 'Invalid upload request. Please select an image again.',
  500: 'Image analysis failed. Please try again.',
  502: 'The backend server is unavailable. Please try again.',
  503: 'Server is busy or unavailable. Please try again.',
  504: 'The server took too long to respond. Please try again.',
  429: 'Too many requests. Please wait before trying again.',
}

export async function predictImage(file) {
  const formData = new FormData()
  formData.append('file', file)

  let response

  try {
    response = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      body: formData
    })
  } catch {
    throw new Error(
      'Unable to connect to the server. Please try again.'
    )
  }

  const data = await response.json().catch(() => null)

  if (!response.ok) {
    if (
      response.status === 400 &&
      typeof data?.detail === 'string'
    ) {
      throw new Error(data.detail)
    }

    throw new Error(
      ERROR_MESSAGES[response.status] ||
      'Unable to analyze the image. Please try again.'
    )
  }

  if (
    !data ||
    !['Real', 'AI-generated'].includes(data.label) ||
    typeof data.ai_score !== 'number' ||
    !Number.isFinite(data.ai_score) ||
    data.ai_score < 0 ||
    data.ai_score > 1
  ) {
    throw new Error(
      'Invalid prediction response from the server.'
    )
  }

  return data
}