// A Toffoli gate and a few gates outside the Clifford+T basis. The script
// synthesize_clifford_t.py writes the Clifford+T version to
// example-synthesized.qasm.
OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;

t q[0];
h q[0];
cx q[0], q[1];

c = measure q;
