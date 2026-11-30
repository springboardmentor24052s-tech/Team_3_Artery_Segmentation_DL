import { useEffect, useState } from 'react'
import {
  Navigate,
  Outlet,
  Route,
  Routes,
  useOutletContext
} from 'react-router-dom'

import AppLayout from './layouts/AppLayout'
import Login from './Pages/Login'
import Registration from './Pages/Registration'
import Dashboard from './Pages/Dashboard'
import Cases from './Pages/Cases'
import ArteryAnalysis from './Pages/ArteryAnalysis'
import ModelAnalytics from './Pages/ModelAnalytics'
import Reports from './Pages/Reports'
import AdminUsers from './Pages/AdminUsers'
import { apiGet } from './Services/api'

const DATA_ACCESS_ROLES = ['clinician', 'medical_researcher', 'admin']

function cachedUser() {
  try {
    return JSON.parse(localStorage.getItem('current_user') || 'null')
  } catch {
    return null
  }
}

function ProtectedLayout() {
  const [authenticated, setAuthenticated] = useState(
    Boolean(localStorage.getItem('access_token'))
  )
  const [user, setUser] = useState(cachedUser)
  const [checking, setChecking] = useState(
    Boolean(localStorage.getItem('access_token'))
  )
  const [authError, setAuthError] = useState('')

  useEffect(() => {
    const expireSession = event => {
      setAuthError(event.detail?.message || '')
      setAuthenticated(false)
    }
    window.addEventListener('auth-expired', expireSession)
    if (localStorage.getItem('access_token')) {
      apiGet('/auth/me')
        .then(currentUser => {
          setUser(currentUser)
          localStorage.setItem('current_user', JSON.stringify(currentUser))
        })
        .catch(error => {
          localStorage.removeItem('access_token')
          localStorage.removeItem('current_user')
          setUser(null)
          setAuthError(error.message)
          setAuthenticated(false)
        })
        .finally(() => setChecking(false))
    }
    return () => window.removeEventListener('auth-expired', expireSession)
  }, [])

  if (!authenticated) {
    return <Navigate to="/login" replace state={{ authError }} />
  }

  if (checking || !user) {
    return <div className="page-loading" role="status">Checking your account…</div>
  }

  return (
    <AppLayout user={user}>
      <Outlet context={{ user }} />
    </AppLayout>
  )
}

function RoleRoute({ allowedRoles, children }) {
  const { user } = useOutletContext()
  if (!allowedRoles.includes(user.role)) {
    return (
      <Navigate
        to={user.role === 'data_scientist' ? '/model-analytics' : '/overview'}
        replace
      />
    )
  }
  return children
}

function HomeRoute() {
  const { user } = useOutletContext()
  return (
    <Navigate
      to={user.role === 'data_scientist' ? '/model-analytics' : '/overview'}
      replace
    />
  )
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/register" element={<Registration />} />

      <Route element={<ProtectedLayout />}>
        <Route path="/" element={<HomeRoute />} />

        <Route path="/overview" element={
          <RoleRoute allowedRoles={DATA_ACCESS_ROLES}>
            <Dashboard />
          </RoleRoute>
        } />
        <Route path="/dashboard" element={<Navigate to="/overview" replace />} />

        <Route path="/cases" element={
          <RoleRoute allowedRoles={DATA_ACCESS_ROLES}>
            <Cases />
          </RoleRoute>
        } />
        <Route path="/artery-analysis" element={
          <RoleRoute allowedRoles={DATA_ACCESS_ROLES}>
            <ArteryAnalysis />
          </RoleRoute>
        } />
        <Route path="/segmentation" element={<Navigate to="/artery-analysis" replace />} />
        <Route path="/stenosis" element={<Navigate to="/artery-analysis" replace />} />

        <Route path="/model-analytics" element={<ModelAnalytics />} />
        <Route path="/analytics" element={<Navigate to="/model-analytics" replace />} />

        <Route path="/reports" element={
          <RoleRoute allowedRoles={DATA_ACCESS_ROLES}>
            <Reports />
          </RoleRoute>
        } />
        <Route path="/admin/users" element={
          <RoleRoute allowedRoles={['admin']}>
            <AdminUsers />
          </RoleRoute>
        } />
      </Route>

      <Route path="*" element={<Navigate to="/overview" replace />} />
    </Routes>
  )
}