import { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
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
  UserCog,
  X
} from 'lucide-react'

const baseNavigation = [
  { label: 'Overview', path: '/overview', icon: LayoutDashboard },
  { label: 'Patients & Cases', path: '/cases', icon: Users },
  { label: 'Artery Analysis', path: '/artery-analysis', icon: Activity },
  { label: 'Model Analytics', path: '/model-analytics', icon: ChartNoAxesCombined },
  { label: 'Reports', path: '/reports', icon: FileText }
]

export default function AppLayout({ user, children }) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const navigate = useNavigate()
  const role = user?.role
  const navigation = role === 'data_scientist'
    ? baseNavigation.filter(item => item.path === '/model-analytics')
    : [
        ...baseNavigation,
        ...(role === 'admin'
          ? [{ label: 'Administration', path: '/admin/users', icon: UserCog }]
          : [])
      ]
  const initials = (user?.full_name || 'User')
    .split(/\s+/)
    .slice(0, 2)
    .map(name => name[0])
    .join('')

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

            <div
              className="user-avatar"
              title={`${user?.full_name || 'User'} · ${role || 'account'}`}
            >
              {initials}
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