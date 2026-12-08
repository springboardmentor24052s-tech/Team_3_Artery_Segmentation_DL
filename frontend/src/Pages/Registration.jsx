import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  Activity,
  AtSign,
  ArrowRight,
  Eye,
  EyeOff,
  LockKeyhole,
  Mail,
  UserRound
} from 'lucide-react'

import { apiPost } from '../Services/api'

const initialForm = {
  full_name: '',
  username: '',
  email: '',
  requested_role: 'medical_researcher',
  password: '',
  confirm_password: ''
}

export default function Registration() {
  const navigate = useNavigate()
  const [form, setForm] = useState(initialForm)
  const [fieldErrors, setFieldErrors] = useState({})
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showPassword, setShowPassword] = useState(false)

  const updateField = event => {
    const { name, value } = event.target
    setForm(current => ({ ...current, [name]: value }))
    setFieldErrors(current => ({ ...current, [name]: '' }))
    setError('')
  }

  const validate = () => {
    const errors = {}
    if (form.full_name.trim().length < 2) {
      errors.full_name = 'Enter your full name (at least 2 characters).'
    }
    if (!/^[a-zA-Z0-9_.-]{3,32}$/.test(form.username.trim())) {
      errors.username = 'Use 3–32 letters, numbers, dots, underscores or hyphens.'
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email.trim())) {
      errors.email = 'Enter a valid email address.'
    }
    if (!form.password.trim() || form.password.length < 8 || form.password.length > 128) {
      errors.password = 'Password must be between 8 and 128 characters.'
    }
    if (form.confirm_password !== form.password) {
      errors.confirm_password = 'Passwords do not match.'
    }
    return errors
  }

  const handleRegister = async event => {
    event.preventDefault()
    setError('')
    const clientErrors = validate()
    setFieldErrors(clientErrors)
    if (Object.keys(clientErrors).length) return

    setLoading(true)
    try {
      await apiPost('/auth/register', {
        full_name: form.full_name.trim(),
        username: form.username.trim(),
        email: form.email.trim(),
        requested_role: form.requested_role,
        password: form.password
      })
      navigate('/login', {
        replace: true,
        state: { registrationSuccess: true }
      })
    } catch (registrationError) {
      const details = registrationError.data?.detail
      if (Array.isArray(details)) {
        const serverErrors = {}
        details.forEach(issue => {
          const field = Array.isArray(issue.loc) ? issue.loc.at(-1) : ''
          if (field && field in initialForm) {
            serverErrors[field] = issue.msg
          }
        })
        setFieldErrors(serverErrors)
        if (!Object.keys(serverErrors).length) setError(registrationError.message)
      } else if (registrationError.status === 409) {
        const conflictFields = {}
        if (/email/i.test(registrationError.message)) {
          conflictFields.email = registrationError.message
        }
        if (/username/i.test(registrationError.message)) {
          conflictFields.username = registrationError.message
        }
        if (Object.keys(conflictFields).length) {
          setFieldErrors(conflictFields)
        } else {
          setError(registrationError.message)
        }
      } else {
        setError(registrationError.message)
      }
    } finally {
      setLoading(false)
    }
  }

  const fieldError = name => fieldErrors[name] && (
    <span className="auth-field-error" role="alert">{fieldErrors[name]}</span>
  )

  return (
    <div className="login-page">
      <div className="login-brand">
        <div className="login-brand-icon"><Activity size={25} /></div>
        <span>ARTERY<span className="brand-accent">AI</span></span>
      </div>

      <div className="login-card">
        <div className="login-icon"><Activity size={27} /></div>
        <span className="eyebrow">RESEARCH WORKSPACE</span>
        <h1>Create your account</h1>
        <p className="login-subtitle">
          Register to access the artery imaging research workspace.
        </p>

        <form onSubmit={handleRegister} noValidate>
          <div className="form-group">
            <label htmlFor="full_name">Full name</label>
            <div className="login-input-wrap">
              <UserRound size={18} />
              <input
                id="full_name"
                name="full_name"
                type="text"
                autoComplete="name"
                maxLength={150}
                value={form.full_name}
                onChange={updateField}
                required
              />
            </div>
            {fieldError('full_name')}
          </div>

          <div className="form-group">
            <label htmlFor="username">Username</label>
            <div className="login-input-wrap">
              <AtSign size={18} />
              <input
                id="username"
                name="username"
                type="text"
                autoComplete="username"
                minLength={3}
                maxLength={32}
                value={form.username}
                onChange={updateField}
                required
              />
            </div>
            {fieldError('username')}
          </div>

          <div className="form-group">
            <label htmlFor="email">Email address</label>
            <div className="login-input-wrap">
              <Mail size={18} />
              <input
                id="email"
                name="email"
                type="email"
                autoComplete="email"
                maxLength={254}
                value={form.email}
                onChange={updateField}
                required
              />
            </div>
            {fieldError('email')}
          </div>

          <div className="form-group">
            <label htmlFor="requested_role">Requested access role</label>
            <div className="login-input-wrap">
              <select
                id="requested_role"
                name="requested_role"
                value={form.requested_role}
                onChange={updateField}
              >
                <option value="medical_researcher">Medical researcher</option>
                <option value="clinician">Clinician</option>
                <option value="data_scientist">Data scientist</option>
              </select>
            </div>
            <span className="auth-role-note">
              Your account remains pending until an administrator approves it.
              Data-scientist patient access is disabled until de-identification is supported.
            </span>
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <div className="login-input-wrap">
              <LockKeyhole size={18} />
              <input
                id="password"
                name="password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="new-password"
                minLength={8}
                maxLength={128}
                value={form.password}
                onChange={updateField}
                required
              />
              <button
                type="button"
                className="password-toggle"
                onClick={() => setShowPassword(current => !current)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
            {fieldError('password')}
          </div>

          <div className="form-group">
            <label htmlFor="confirm_password">Confirm password</label>
            <div className="login-input-wrap">
              <LockKeyhole size={18} />
              <input
                id="confirm_password"
                name="confirm_password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="new-password"
                value={form.confirm_password}
                onChange={updateField}
                required
              />
            </div>
            {fieldError('confirm_password')}
          </div>

          {error && <div className="login-error" role="alert">{error}</div>}

          <button type="submit" className="login-submit" disabled={loading}>
            {loading ? 'Creating account…' : 'Create account'}
            <ArrowRight size={18} />
          </button>
        </form>

        <p className="auth-switch">
          Already registered? <Link to="/login">Sign in</Link>
        </p>
      </div>

      <p className="login-disclaimer">
        Artery Segmentation & Stenosis Detection · Research Project
      </p>
    </div>
  )
}
