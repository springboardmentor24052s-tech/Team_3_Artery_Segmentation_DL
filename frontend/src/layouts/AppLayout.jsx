
import { useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  ChartNoAxesCombined,
  FileText,
  HeartPulse,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  Users,
  Activity,
  X,
  UserCircle
} from 'lucide-react'

const navigationByRole = {
  radiologist_clinician: [
    { label: 'Overview', path: '/overview', icon: LayoutDashboard },
    { label: 'Patients & Cases', path: '/cases', icon: Users },
    { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
    { label: 'Reports', path: '/reports', icon: FileText }
  ],

  medical_researcher: [
    { label: 'Overview', path: '/overview', icon: LayoutDashboard },
    { label: 'Patients & Cases', path: '/cases', icon: Users },
    { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
    { label: 'Reports', path: '/reports', icon: FileText }
  ],

  data_scientist_ml_engineer: [
    { label: 'Overview', path: '/overview', icon: LayoutDashboard },
    { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
    { label: 'Model Analytics', path: '/model-analytics', icon: ChartNoAxesCombined }
  ],

  administrator: [
    { label: 'Overview', path: '/overview', icon: LayoutDashboard },
    { label: 'Patients & Cases', path: '/cases', icon: Users },
    { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
    { label: 'Model Analytics', path: '/model-analytics', icon: ChartNoAxesCombined },
    { label: 'Reports', path: '/reports', icon: FileText }
  ],

  patient: [
    { label: 'My Dashboard', path: '/overview', icon: LayoutDashboard },
    { label: 'My Reports', path: '/reports', icon: FileText },
    { label: 'My Profile', path: '/profile', icon: UserCircle }
  ]
}

const roleLabels = {
  radiologist_clinician: 'Radiologist / Clinician',
  medical_researcher: 'Medical Researcher',
  data_scientist_ml_engineer: 'Data Scientist / ML Engineer',
  administrator: 'Administrator',
  patient: 'Patient'
}

export default function AppLayout() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const navigate = useNavigate()

  let currentUser = {}

  try {
    currentUser = JSON.parse(
      localStorage.getItem('current_user') || '{}'
    )
  } catch {
    currentUser = {}
  }

  const role = currentUser.role || 'medical_researcher'

  const navigation =
    navigationByRole[role] || navigationByRole.medical_researcher

  const displayName =
    currentUser.full_name ||
    currentUser.username ||
    currentUser.email ||
    'User'

  const initials = displayName
    .split(/\s+/)
    .map(part => part[0])
    .join('')
    .slice(0, 2)
    .toUpperCase()

  const closeMobileMenu = () => {
    setMobileOpen(false)
  }

  const handleLogout = () => {
    localStorage.removeItem('access_token')
    localStorage.removeItem('current_user')
    closeMobileMenu()
    navigate('/login', { replace: true })
  }

  return (
    <div className="app-shell">

      {mobileOpen && (
        <button
          type="button"
          className="mobile-overlay"
          aria-label="Close navigation menu"
          onClick={closeMobileMenu}
        />
      )}

      <aside
        id="app-sidebar"
        className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`}
        aria-label="Main navigation"
      >

        <div className="brand">
          <div className="brand-icon">
            <HeartPulse size={23} />
          </div>

          <div>
            <h2>
              Artery<span>AI</span>
            </h2>
            <p>Medical Intelligence</p>
          </div>

          <button
            type="button"
            className="sidebar-close"
            onClick={closeMobileMenu}
            aria-label="Close menu"
          >
            <X size={19} />
          </button>
        </div>

        <div className="sidebar-section-label">
          WORKSPACE
        </div>

        <nav className="sidebar-nav">
          {navigation.map(({ label, path, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              end
              onClick={closeMobileMenu}
              className={({ isActive }) =>
                `nav-link ${isActive ? 'nav-link-active' : ''}`
              }
            >
              <Icon size={19} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="sidebar-status">
            <div className="status-indicator" />

            <div>
              <strong>AI Engine</strong>
              <span>Milestone 3 Active</span>
            </div>
          </div>

          <button
            type="button"
            className="logout-link"
            onClick={handleLogout}
          >
            <LogOut size={18} />
            <span>Sign out</span>
          </button>

        </div>
      </aside>

      <main className="main-area">

        <header className="topbar">

          <div className="topbar-left">

            <button
              type="button"
              className="mobile-menu"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={mobileOpen}
              aria-controls="app-sidebar"
            >
              <Menu size={21} />
            </button>

            <div>
              <span className="topbar-eyebrow">
                MEDICAL AI PLATFORM
              </span>

              <p>
                Artery Segmentation & Stenosis Detection
              </p>
            </div>

          </div>

          <div className="topbar-right">

            <div className="secure-label">
              <ShieldCheck size={16} />
              <span>Clinical Decision Support</span>
            </div>

            <div className="user-avatar" title={displayName}>
              {initials}
            </div>

            <div>
              <strong
                style={{
                  fontSize: '12px',
                  display: 'block'
                }}
              >
                {displayName}
              </strong>

              <span
                style={{
                  fontSize: '10px',
                  color: '#94a3b8'
                }}
              >
                {roleLabels[role] || 'User'}
              </span>
            </div>

          </div>
        </header>

        <section className="page-content">
          <Outlet />
        </section>

      </main>
    </div>
  )
}
