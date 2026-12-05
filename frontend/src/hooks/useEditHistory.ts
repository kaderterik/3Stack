import { useReducer } from 'react'
import type { NoseParameter, NoseParameters } from '../types/simulation'

export const zeroParameters: NoseParameters = {
  noseLength: 0,
  tipProjection: 0,
  tipRotation: 0,
  bridgeHeight: 0,
  noseWidth: 0,
  alarWidth: 0,
}

const parameterKeys = Object.keys(zeroParameters) as NoseParameter[]
export function sameParameters(a: NoseParameters, b: NoseParameters) {
  return parameterKeys.every((key) => a[key] === b[key])
}

type History = { values: NoseParameters; committed: NoseParameters; past: NoseParameters[] }
type Action =
  | { kind: 'update'; parameter: NoseParameter; value: number }
  | { kind: 'reset'; parameter?: NoseParameter }
  | { kind: 'commit' | 'undo' }

const emptyHistory: History = { values: zeroParameters, committed: zeroParameters, past: [] }

function commit(history: History, values: NoseParameters): History {
  if (sameParameters(history.committed, values)) return { ...history, values: history.committed }
  return { values, committed: values, past: [...history.past.slice(-49), history.committed] }
}

function reduceHistory(history: History, action: Action): History {
  switch (action.kind) {
    case 'update':
      return { ...history, values: { ...history.values, [action.parameter]: action.value } }
    case 'commit':
      return commit(history, history.values)
    case 'reset': {
      const current = commit(history, history.values)
      return commit(current, action.parameter ? { ...current.values, [action.parameter]: 0 } : zeroParameters)
    }
    case 'undo': {
      const current = commit(history, history.values)
      const previous = current.past.at(-1)
      return previous ? { values: previous, committed: previous, past: current.past.slice(0, -1) } : current
    }
  }
}

export function useEditHistory(sessionId: string) {
  const [state, dispatch] = useReducer(
    (previous: { id: string; history: History }, next: { id: string; action: Action }) => ({
      id: next.id,
      history: reduceHistory(previous.id === next.id ? previous.history : emptyHistory, next.action),
    }),
    { id: sessionId, history: emptyHistory },
  )
  const history = state.id === sessionId ? state.history : emptyHistory
  const apply = (action: Action) => dispatch({ id: sessionId, action })

  return {
    values: history.values,
    committed: history.committed,
    canUndo: history.past.length > 0 || !sameParameters(history.values, history.committed),
    update: (parameter: NoseParameter, value: number) => apply({ kind: 'update', parameter, value }),
    commit: () => apply({ kind: 'commit' }),
    reset: (parameter?: NoseParameter) => apply({ kind: 'reset', parameter }),
    undo: () => apply({ kind: 'undo' }),
  }
}
