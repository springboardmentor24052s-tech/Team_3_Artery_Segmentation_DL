import { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import {
  Activity,
  ChartNoAxesCombined,
  FileText,
  HeartPulse,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  UserCog,
  Users,
  X
} from 'lucide-react'

const commonNavigation = [
  { label: 'Overview', path: '/overview', icon: LayoutDashboard },
  { label: 'Patients & Cases', path: '/cases', icon: Users },
  { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
  { label: 'Reports', path: '/reports', icon: FileText }
]

const navigationByRole = {
  clinician: commonNavigation,
  medical_researcher: commonNavigation,
  data_scientist: [
    { label: 'Model Analytics', path: '/model-analytics', icon: ChartNoAxesCombined }
  ],
  admin: [
    ...commonNavigation,
    { label: 'Model Analytics', path: '/model-analytics', icon: ChartNoAxesCombined },
    { label: 'Administration', path: '/admin/users', icon: UserCog }
  ]
}

const roleLabels = {
  clinician: 'Radiologist / Clinician',
  medical_researcher: 'Medical Researcher',
  data_scientist: 'Data Scientist / ML Engineer',
  admin: 'Administrator'
}

export default function AppLayout({ user, children }) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const navigate = useNavigate()
  const role = user?.role
  const navigation = navigationByRole[role] || commonNavigation
  const displayName =
    user?.full_name || user?.username || user?.email || 'User'
  const initials = displayName
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map(part => part[0])
    .join('')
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

        <div className="sidebar-section-label">WORKSPACE</div>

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
              <span className="topbar-eyebrow">MEDICAL AI PLATFORM</span>
              <p>Artery Segmentation & Stenosis Detection</p>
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
          {children}
        </section>
      </main>
    </div>
  )
}
