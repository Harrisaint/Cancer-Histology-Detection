import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from './App';

jest.mock('./components/ImageSelector', () => function Selector({ onImageSelect }) {
  return <><button onClick={() => onImageSelect({ filename: 'first.png', category: 'benign' })}>First sample</button><button onClick={() => onImageSelect({ filename: 'second.png', category: 'malignant' })}>Second sample</button></>;
});
jest.mock('./components/Monitoring', () => () => null);
jest.mock('framer-motion', () => {
  const React = require('react');
  const components = {};
  return { motion: new Proxy({}, { get: (_, tag) => {
    if (!components[tag]) components[tag] = React.forwardRef(({ initial, animate, transition, whileInView, viewport, ...props }, ref) => React.createElement(tag, { ...props, ref }));
    return components[tag];
  } }) };
});
const result = (label = 'benign') => ({ predictedLabel: label, confidence: .48, malignantProbability: .52, decisionThreshold: .55, actualLabel: 'uploaded', input_flagged_as_outlier: true });
const response = data => ({ ok: true, json: async () => data });
afterEach(() => jest.restoreAllMocks());

test('shows research disclosure and accurate score semantics with outlier warning', async () => {
  global.fetch = jest.fn().mockResolvedValue(response(result()));
  render(<App />);
  expect(screen.getByRole('note')).toHaveTextContent('Not clinically validated');
  fireEvent.click(screen.getByText('First sample'));
  expect(await screen.findByText(/Predicted-class score: 48.0%/)).toBeInTheDocument();
  expect(screen.getByText(/Malignant probability: 52.0%/)).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent('Statistical input outlier');
});

test('ignores a stale prediction after a newer image selection', async () => {
  let finishFirst;
  global.fetch = jest.fn().mockImplementationOnce(() => new Promise(resolve => { finishFirst = resolve; })).mockResolvedValueOnce(response(result('malignant')));
  render(<App />);
  fireEvent.click(screen.getByText('First sample'));
  fireEvent.click(screen.getByText('Second sample'));
  await screen.findByText('Malignant', { selector: '.MuiChip-label' });
  finishFirst(response(result('benign')));
  await waitFor(() => expect(screen.queryByText('Benign', { selector: '.MuiChip-label' })).not.toBeInTheDocument());
});

test('displays backend failures without a prediction', async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: false, status: 503 });
  render(<App />);
  fireEvent.click(screen.getByText('First sample'));
  expect(await screen.findByText(/Server error: 503/)).toBeInTheDocument();
  expect(screen.queryByText(/Predicted-class score:/)).not.toBeInTheDocument();
});
