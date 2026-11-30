import { useCallback, useEffect, useMemo, useState } from 'react'
import { Check, ClipboardList, ShieldCheck, UserRound, X } from 'lucide-react'

import { apiDelete, apiGet, apiPatch, apiPost } from '../Services/api'
import './AdminUsers.css'

const roleOptions = [
  ['clinician', 'Clinician'],
  ['medical_researcher', 'Medical researcher'],
  ['data_scientist', 'Data scientist'],
  ['admin', 'Administrator']
]

function displayDate(value) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '—' : date.toLocaleString()
}

export default function AdminUsers() {
  const [users, setUsers] = useState([])
  const [cases, setCases] = useState([])
  const [auditLogs, setAuditLogs] = useState([])
  const [selectedCaseId, setSelectedCaseId] = useState('')
  const [grants, setGrants] = useState([])
  const [selectedClinician, setSelectedClinician] = useState('')
  const [roleDrafts, setRoleDrafts] = useState({})
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [loading, setLoading] = useState(true)
  const [working, setWorking] = useState(false)

  const refresh = useCallback(async () => {
    const [nextUsers, nextCases, nextLogs] = await Promise.all([
      apiGet('/auth/admin/users?limit=500'),
      apiGet('/cases'),
      apiGet('/auth/admin/audit-logs?limit=100')
    ])
    setUsers(nextUsers)
    setCases(nextCases)
    setAuditLogs(nextLogs)
    setRoleDrafts(Object.fromEntries(nextUsers.map(user => [user.id, user.role])))
    setSelectedCaseId(current => current || nextCases[0]?.id || '')
  }, [])

  useEffect(() => {
    let active = true
    Promise.all([
      apiGet('/auth/admin/users?limit=500'),
      apiGet('/cases'),
      apiGet('/auth/admin/audit-logs?limit=100')
    ])
      .then(([nextUsers, nextCases, nextLogs]) => {
        if (!active) return
        setUsers(nextUsers)
        setCases(nextCases)
        setAuditLogs(nextLogs)
        setRoleDrafts(Object.fromEntries(
          nextUsers.map(user => [user.id, user.role])
        ))
        setSelectedCaseId(current => current || nextCases[0]?.id || '')
      })
      .catch(loadError => {
        if (active) setError(loadError.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [refresh])

  useEffect(() => {
    let active = true
    if (!selectedCaseId) {
      return undefined
    }
    apiGet(`/cases/${encodeURIComponent(selectedCaseId)}/access-grants`)
      .then(result => {
        if (active) setGrants(result)
      })
      .catch(loadError => {
        if (active) setError(loadError.message)
      })
    return () => { active = false }
  }, [selectedCaseId])

  const pendingUsers = useMemo(
    () => users.filter(user => user.account_status === 'pending'),
    [users]
  )
  const activeClinicians = useMemo(
    () => users.filter(
      user => user.account_status === 'active' && user.role === 'clinician'
    ),
    [users]
  )

  const runAction = async (successMessage, action) => {
    setWorking(true)
    setError('')
    setSuccess('')
    try {
      await action()
      await refresh()
      setSuccess(successMessage)
    } catch (actionError) {
      setError(actionError.message)
    } finally {
      setWorking(false)
    }
  }

  const loadGrants = async () => {
    if (!selectedCaseId) return
    setGrants(await apiGet(
      `/cases/${encodeURIComponent(selectedCaseId)}/access-grants`
    ))
  }

  const approveUser = user => runAction(
    `${user.email} approved.`,
    () => apiPost(
      `/auth/admin/users/${encodeURIComponent(user.id)}/approve`,
      {}
    )
  )

  const rejectUser = user => runAction(
    `${user.email} rejected.`,
    () => apiPost(
      `/auth/admin/users/${encodeURIComponent(user.id)}/reject`,
      {}
    )
  )

  const updateRole = user => runAction(
    `Role updated for ${user.email}.`,
    () => apiPatch(
      `/auth/admin/users/${encodeURIComponent(user.id)}/role`,
      { role: roleDrafts[user.id] || user.role }
    )
  )

  const updateStatus = (user, accountStatus) => runAction(
    `Account status updated for ${user.email}.`,
    () => apiPatch(
      `/auth/admin/users/${encodeURIComponent(user.id)}/status`,
      { status: accountStatus }
    )
  )

  const updateResearchApproval = approved => runAction(
    `Research access ${approved ? 'approved' : 'revoked'} for the selected case.`,
    () => apiPatch(
      `/cases/${encodeURIComponent(selectedCaseId)}/research-approval`,
      { approved }
    )
  )

  const grantAccess = async () => {
    await apiPost(
      `/cases/${encodeURIComponent(selectedCaseId)}/access-grants`,
      { user_id: selectedClinician }
    )
    await loadGrants()
  }

  const revokeAccess = async userId => {
    await apiDelete(
      `/cases/${encodeURIComponent(selectedCaseId)}/access-grants/${encodeURIComponent(userId)}`
    )
    await loadGrants()
  }

  const selectedCase = cases.find(record => record.id === selectedCaseId)
  const availableClinicians = activeClinicians.filter(
    user => !grants.some(grant => grant.user_id === user.id)
  )

  return (
    <div className="admin-page">
      <header className="admin-heading">
        <div>
          <span className="admin-eyebrow">ACCESS GOVERNANCE</span>
          <h1>Administration</h1>
          <p>Review registrations, role assignments, case approvals and audit activity.</p>
        </div>
        <div className="admin-heading-icon"><ShieldCheck size={23} /></div>
      </header>

      {error && <div className="admin-alert admin-alert-error" role="alert">{error}</div>}
      {success && <div className="admin-alert admin-alert-success" role="status">{success}</div>}
      {loading && <div className="admin-loading" role="status">Loading administration data…</div>}

      {!loading && (
        <>
          <section className="admin-panel">
            <div className="admin-panel-heading">
              <div>
                <span className="admin-panel-icon"><UserRound size={18} /></span>
                <h2>User accounts</h2>
              </div>
              <span className="admin-count">{pendingUsers.length} pending</span>
            </div>

            {pendingUsers.length > 0 && (
              <div className="admin-pending-list">
                {pendingUsers.map(user => (
                  <article className="admin-pending-row" key={user.id}>
                    <div className="admin-user-identity">
                      <strong>{user.full_name}</strong>
                      <span>{user.email} · {user.username}</span>
                      <small>
                        Requested: {roleOptions.find(([value]) => value === user.requested_role)?.[1] || 'Medical researcher'}
                        {' · '}Registered {displayDate(user.created_at)}
                      </small>
                    </div>
                    <div className="admin-row-actions">
                      <button
                        type="button"
                        className="admin-button admin-button-primary"
                        disabled={working}
                        onClick={() => approveUser(user)}
                      >
                        <Check size={15} /> Approve request
                      </button>
                      <button
                        type="button"
                        className="admin-button admin-button-danger"
                        disabled={working}
                        onClick={() => rejectUser(user)}
                      >
                        <X size={15} /> Reject
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            )}

            <div className="admin-table-wrap">
              <table className="admin-table">
                <thead>
                  <tr>
                    <th>User</th>
                    <th>Role</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {users.filter(user => user.account_status !== 'pending').map(user => (
                    <tr key={user.id}>
                      <td>
                        <strong>{user.full_name}</strong>
                        <span>{user.email}</span>
                      </td>
                      <td>
                        <select
                          value={roleDrafts[user.id] || user.role}
                          onChange={event => setRoleDrafts(current => ({
                            ...current,
                            [user.id]: event.target.value
                          }))}
                          aria-label={`Role for ${user.email}`}
                          disabled={working || user.account_status === 'rejected'}
                        >
                          {roleOptions.map(([value, label]) => (
                            <option key={value} value={value}>{label}</option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <select
                          value={user.account_status}
                          onChange={event => updateStatus(user, event.target.value)}
                          aria-label={`Status for ${user.email}`}
                          disabled={working}
                        >
                          {['active', 'inactive', 'suspended'].map(value => (
                            <option key={value} value={value}>{value}</option>
                          ))}
                          {user.account_status === 'rejected' && (
                            <option value="rejected" disabled>rejected</option>
                          )}
                        </select>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="admin-button"
                          disabled={
                            working ||
                            user.account_status === 'rejected' ||
                            (roleDrafts[user.id] || user.role) === user.role
                          }
                          onClick={() => updateRole(user)}
                        >
                          Save role
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="admin-panel">
            <div className="admin-panel-heading">
              <div>
                <span className="admin-panel-icon"><ClipboardList size={18} /></span>
                <h2>Case access and research approval</h2>
              </div>
            </div>
            <div className="admin-case-controls">
              <label>
                Imaging case
                <select
                  value={selectedCaseId}
                  onChange={event => {
                    setSelectedCaseId(event.target.value)
                    setSelectedClinician('')
                  }}
                >
                  {cases.map(record => (
                    <option key={record.id} value={record.id}>
                      {record.id} · {record.modality}
                    </option>
                  ))}
                </select>
              </label>
              {selectedCase && (
                <div className="admin-case-approval">
                  <span>
                    Research access: {selectedCase.research_approved ? 'Approved' : 'Not approved'}
                  </span>
                  <button
                    type="button"
                    className="admin-button"
                    disabled={working}
                    onClick={() => updateResearchApproval(!selectedCase.research_approved)}
                  >
                    {selectedCase.research_approved ? 'Revoke approval' : 'Approve research access'}
                  </button>
                </div>
              )}
            </div>

            {selectedCase && (
              <div className="admin-grants">
                <div className="admin-grant-controls">
                  <label>
                    Assign clinician
                    <select
                      value={selectedClinician}
                      onChange={event => setSelectedClinician(event.target.value)}
                    >
                      <option value="">Select an active clinician</option>
                      {availableClinicians.map(user => (
                        <option key={user.id} value={user.id}>
                          {user.full_name} · {user.username}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    className="admin-button admin-button-primary"
                    disabled={working || !selectedClinician}
                    onClick={() => runAction('Case access granted.', grantAccess)}
                  >
                    Grant access
                  </button>
                </div>
                {grants.map(grant => (
                  <div className="admin-grant-row" key={grant.id}>
                    <span>{grant.full_name} · {grant.username}</span>
                    <button
                      type="button"
                      className="admin-button admin-button-danger"
                      disabled={working}
                      onClick={() => runAction(
                        `Case access revoked for ${grant.username}.`,
                        () => revokeAccess(grant.user_id)
                      )}
                    >
                      Revoke
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="admin-panel">
            <div className="admin-panel-heading">
              <div>
                <span className="admin-panel-icon"><ClipboardList size={18} /></span>
                <h2>Recent audit activity</h2>
              </div>
              <span className="admin-count">Latest {auditLogs.length}</span>
            </div>
            <div className="admin-table-wrap">
              <table className="admin-table admin-audit-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Action</th>
                    <th>Actor</th>
                    <th>Record</th>
                  </tr>
                </thead>
                <tbody>
                  {auditLogs.map(entry => (
                    <tr key={entry.id}>
                      <td>{displayDate(entry.created_at)}</td>
                      <td>{entry.action}</td>
                      <td>{entry.user_id || 'System'}</td>
                      <td>{entry.entity_type || '—'}{entry.entity_id ? ` · ${entry.entity_id}` : ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <p className="admin-disclaimer">
            Data-scientist access to patient and image records remains disabled until a verified
            de-identification workflow is implemented.
          </p>
        </>
      )}
    </div>
  )
}
