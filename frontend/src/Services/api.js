export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {})
  const token = localStorage.getItem('access_token')
  if (token) headers.set('Authorization', `Bearer ${token}`)

  if (options.body && !(options.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json')
  }

  let response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers
    })
  } catch {
    throw new Error('Could not connect to the API. Check that the backend is running.')
  }

  const accountStatus = response.headers.get('x-account-status')
  if (token && (response.status === 401 || accountStatus)) {
    localStorage.removeItem('access_token')
    localStorage.removeItem('current_user')
    window.dispatchEvent(new CustomEvent('auth-expired', {
      detail: {
        message: accountStatus
          ? `Your account is ${accountStatus}. Contact an administrator.`
          : 'Your session expired. Please sign in again.'
      }
    }))
  }

  if (!response.ok) {
    const responseText = await response.text()
    let data = responseText
    if (responseText) {
      try {
        data = JSON.parse(responseText)
      } catch {
        data = responseText
      }
    }
    const detail = typeof data === 'object' && data !== null
      ? data.detail || data.message || `Request failed (${response.status})`
      : data || `Request failed (${response.status})`
    const message = Array.isArray(detail)
      ? detail.map(issue => {
          const field = Array.isArray(issue.loc) ? issue.loc.at(-1) : ''
          return field ? `${field}: ${issue.msg}` : issue.msg
        }).join(' ')
      : String(detail)
    const error = new Error(message)
    error.status = response.status
    error.data = data
    throw error
  }

  if (options.responseType === 'blob') return response.blob()
  if (response.status === 204) return null

  const responseText = await response.text()
  if (!responseText) return null
  let data
  try {
    data = JSON.parse(responseText)
  } catch {
    data = responseText
  }

  if (typeof data === 'object' && data?.error) {
    throw new Error(data.error)
  }

  return data
}

export function apiGet(path) {
  return request(path)
}

export function apiPost(path, body) {
  return request(path, {
    method: 'POST',
    body: body instanceof FormData ? body : JSON.stringify(body)
  })
}

export function apiPatch(path, body) {
  return request(path, {
    method: 'PATCH',
    body: JSON.stringify(body)
  })
}

export function apiDelete(path) {
  return request(path, { method: 'DELETE' })
}

export async function fetchImageUrl(path) {
  const blob = await request(path, { responseType: 'blob' })
  return URL.createObjectURL(blob)
}

export async function downloadReport(reportId, format = 'json') {
  const blob = await request(
    `/reports/${encodeURIComponent(reportId)}/export/${encodeURIComponent(format)}`,
    { responseType: 'blob' }
  )
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `artery-analysis-${reportId}.${format}`
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
