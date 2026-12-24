%% NuGA Tutorial, Part II: Subspaces (blades)
% Sections 5-15 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.
%
% A *blade* is a weighted, oriented $k$-dimensional subspace, the
% computational form of the exterior product
% $A = w\,(q_1 \wedge q_2 \wedge \cdots \wedge q_k)$. The library stores it as
%
% * an $n \times k$ matrix $Q$ with Euclidean-orthonormal columns
%   (|BasisMatrix|),
% * a real signed weight $w$ (|Weight|): the oriented $k$-volume of the
%   parallelogram spanned by the input vectors,
% * the grade $k$ (|SubspaceDimensions|) and the ambient dimension $n$
%   (|SpaceDimensions|).
%
% The factory |space.subspace(columns)| orthonormalises the input (thin QR
% with a sign convention, SVD fallback when the input is rank-deficient) and
% moves the volume into the weight:
%
% $$a_1 \wedge \cdots \wedge a_k = \Big(\prod_j R_{jj}\Big)\, q_1 \wedge \cdots \wedge q_k ,$$
%
% so $|w| = \mathrm{vol}(a_1, \dots, a_k)$ in the Euclidean sense. Linearly
% dependent inputs produce a lower-grade (or zero) blade, never an error.
%
% The metric never touches the stored basis. It enters only through the
% *metric Gram matrix* $G = Q^T M Q$, cached on the blade: the metric volume
% of $A$ is $\sqrt{|\det G|}$, and $A$ is a *null blade* exactly when
% $\mathrm{rank}\, G < k$.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part2'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
mink2 = nuga.CanonicalQuadraticSpace.minkowski(2);   % from Section 2
I3 = eye(3);

%% 5. Creating subspaces
% Spaces build subspaces from columns, vectors, scalars and pseudoscalars:
%
% * one column $v$ gives $q_1 = v / \|v\|$ and $w = \|v\|$;
% * $k \ge 2$ columns give a QR (or, if rank-deficient, SVD) factorisation,
%   and $w = \prod_j R_{jj}$ or $\prod_i \sigma_i$;
% * dependent columns do not fail: they produce a blade of lower grade. A
%   zero column gives the zero blade.
fprintf('--- building blades ---\n');

% the xy-plane, spanned by two non-orthonormal columns
cols = [1, 1; 0, 1; 0, 0];
plane = e3.subspace(cols);                 % = 1 * (e1 ^ e2): the parallelogram has area 1
fprintf('plane: grade %d | weight (area) = %g\n', plane.SubspaceDimensions, round(plane.Weight, 12));
disp('orthonormal basis Q:');
disp(round(plane.BasisMatrix, 6) + 0);

% a vector blade: weight = length
xvec = e3.vector(0, 0, 2);
fprintf('vector blade: weight = %g | toVector = %s\n', xvec.Weight, fmtv(xvec.toVector()));

uBlade = e3.vector(1, 0, 0);
fprintf('vector u: %s | grade %d | weight %g\n', uBlade.toString(), uBlade.SubspaceDimensions, uBlade.Weight);

% A non-unit vector: the constructor normalises it and stores |v| in the weight
A = e3.subspace([3; -1; 2]);
fprintf('A: |w| = %.6f | direction = %s\n', A.Weight, fmtv(A.BasisMatrix));

% Dependent columns collapse to a lower grade (no exception)
dependent = e3.subspace([1, 2; 0, 0; 0, 0]);
fprintf('dependent columns -> grade %d | weight = %.6f\n', dependent.SubspaceDimensions, dependent.Weight);

zeroCol = e3.subspace(zeros(3, 1));
fprintf('zero column -> grade %d | weight %g\n', zeroCol.SubspaceDimensions, zeroCol.Weight);

% scalars and pseudoscalars are blades too
fprintf('scalar(2.5): %s | pseudoscalar(1.0) has grade %d\n', e3.scalar(2.5).toString(), ...
    e3.pseudoscalar(1.0).SubspaceDimensions);

%%
% The weight is the volume of the input parallelogram: for two vectors in
% $\mathbf{R}^3$ it equals the area $|a \times b|$.
fprintf('--- the weight is the volume of the input parallelogram ---\n');

Avec = [2; 0.3; 0.4];
Bvec = [0.4; 1.5; 0.6];
S = e3.subspace([Avec, Bvec]);
fprintf('blade weight = %.6f | |A x B| = %.6f\n', S.Weight, norm(cross(Avec, Bvec)));

corners = [zeros(3, 1), Avec, Avec + Bvec, Bvec];
figure('Name', 'Parallelogram');
patch(corners(1, :), corners(2, :), corners(3, :), [0.56 0.72 0.87], ...
    'FaceAlpha', 0.35, 'EdgeColor', [0.12 0.31 0.47]);
hold on;
quiver3(0, 0, 0, Avec(1), Avec(2), Avec(3), 0, 'Color', [0.84 0.15 0.16], 'LineWidth', 2);
quiver3(0, 0, 0, Bvec(1), Bvec(2), Bvec(3), 0, 'Color', [0.17 0.63 0.17], 'LineWidth', 2);
text(1.05 * Avec(1), 1.05 * Avec(2), 1.05 * Avec(3), 'A', 'Color', [0.84 0.15 0.16]);
text(1.05 * Bvec(1), 1.05 * Bvec(2), 1.05 * Bvec(3), 'B', 'Color', [0.17 0.63 0.17]);
xlim([-0.2, 2.6]); ylim([-0.2, 2.0]); zlim([-0.2, 0.9]);
view(3); grid on;
title('Parallelogram spanned by A and B: the blade weight is its area');
hold off;

%%
% The orthonormalisation step itself: $q_1, q_2$ are an orthonormal basis of
% the same plane, and the weight records the discarded volume.
a1 = cols(:, 1);
a2 = cols(:, 2);
q12 = plane.BasisMatrix;
figure('Name', 'Blade construction');
fill([0, a1(1), a1(1) + a2(1), a2(1)], [0, a1(2), a1(2) + a2(2), a2(2)], [0.12 0.47 0.71], ...
    'FaceAlpha', 0.25, 'EdgeColor', 'none');
hold on;
arrowColors = {[0.12 0.47 0.71], [1 0.5 0.05], [0.17 0.63 0.17], [0.84 0.15 0.16]};
arrowVectors = {a1, a2, q12(:, 1), q12(:, 2)};
arrowNames = {'a_1', 'a_2', 'q_1', 'q_2'};
for k = 1:4
    vec = arrowVectors{k};
    quiver(0, 0, vec(1), vec(2), 0, 'Color', arrowColors{k}, 'LineWidth', 2, 'MaxHeadSize', 0.3);
    text(1.06 * vec(1) + 0.03, 1.06 * vec(2), arrowNames{k}, 'Color', arrowColors{k}, 'FontSize', 12);
end
plot(0, 0, 'ko', 'MarkerSize', 4);
axis equal; xlim([-0.2, 2.3]); ylim([-0.2, 1.6]);
title(sprintf('Blade construction: a_1 \\wedge a_2 = w (q_1 \\wedge q_2), area = %g', plane.Weight));
hold off;

%% 6. Predicates and comparisons
% Blades are compared with five notions of sameness. The distinction matters
% because blades carry orientation and magnitude:
%
%  Predicate                 Condition
%  ------------------------  -----------------------------------------------
%  isSameSpan                same span; weight and orientation ignored
%  isSameOrientedSpan        same span and orientation (a positive multiple)
%  isSameSubspace            equal blades: same span, orientation, magnitude
%  isNegativeSubspace        B = -A
%  isSameUnorientedSubspace  equal magnitude, either orientation
%
% Containment (|contains|, |containsVector|), metric orthogonality
% (|isOrthogonalTo|) and the isoclinicity test (|isIsoclinicTo|) complete the
% set.
fprintf('--- predicates: span, orientation, containment ---\n');

P1 = e3.subspace([1, 0; 0, 1; 0, 0]);   % xy-plane
P2 = e3.subspace([0, 1; 1, 0; 0, 0]);   % same plane, columns swapped
P3 = e3.subspace([2, 0; 0, 2; 0, 0]);   % same plane, weight 4
P4 = e3.subspace([0, 0; 1, 0; 0, 1]);   % yz-plane

pairLabels = {'P1 vs P2 (swapped)', 'P1 vs P3 (weight 4)', 'P1 vs P4 (yz)'};
pairs = {P1, P2; P1, P3; P1, P4};
samenessFlags = cell(1, 3);
for k = 1:3
    samenessFlags{k} = sameness(pairs{k, 1}, pairs{k, 2});
    if isempty(samenessFlags{k})
        fprintf('%-22s -> none of the five\n', pairLabels{k});
    else
        fprintf('%-22s -> %s\n', pairLabels{k}, strjoin(samenessFlags{k}, ', '));
    end
end

fprintf('relative scale: P1 = lambda * P3 with lambda = %g\n', round(P1.getRelativeScale(P3), 6));
fprintf('contains (3,-1,0) : %s\n', string(plane.containsVector([3; -1; 0])));
fprintf('contains (3,-1,1) : %s\n', string(plane.containsVector([3; -1; 1])));
fprintf('P1 contains the line (1,1,0)? %s\n', string(P1.contains(e3.subspace([1; 1; 0]))));
fprintf('P1 contains e3?               %s\n', string(P1.containsVector(I3(:, 3))));
fprintf('P1 orthogonal to e3 axis?     %s\n', string(P1.isOrthogonalTo(e3.vector(0, 0, 1))));
fprintf('P1 orthogonal to P4?          %s (they share e2)\n', string(P1.isOrthogonalTo(P4)));

%%
% Isoclinicity: all principal angles between two subspaces are equal.
e4 = nuga.EuclideanQuadraticSpace.euclidean(4);
P12 = e4.basisSubspace(1, 2);
anglesEqual = P12.getPrincipalAngles(tiltedPlane(e4, 0.3, 0.3));
anglesUnequal = P12.getPrincipalAngles(tiltedPlane(e4, 0.3, 0.7));
isoclinicFlags = [P12.isIsoclinicTo(tiltedPlane(e4, 0.3, 0.3)), P12.isIsoclinicTo(tiltedPlane(e4, 0.3, 0.7))];
fprintf('angles to (0.3, 0.3)-tilted plane: %s -> isoclinic: %s\n', fmtv(anglesEqual), string(isoclinicFlags(1)));
fprintf('angles to (0.3, 0.7)-tilted plane: %s -> isoclinic: %s\n', fmtv(anglesUnequal), string(isoclinicFlags(2)));

%% 7. Geometric algebra products
% With $A = w_A Q_A$ and $B = w_B Q_B$ of equal grade $k$ the *scalar product*
% is
%
% $$A * B = (-1)^{k(k-1)/2}\, w_A w_B \det(Q_A^T M Q_B),$$
%
% an inner product on $k$-blades; in particular
% $A * A = (-1)^{k(k-1)/2} |A|^2$ with $|A|^2 = w^2 \det G$, so a Euclidean
% 2-blade has $A * A = -w^2 < 0$.
%
% The *outer product* $A \wedge B$ (|gaOp|, Python's operator |^|)
% concatenates the bases; when the concatenated columns are dependent the
% result is the zero blade, so $a \wedge a = 0$. The *left contraction*
% $A \rfloor B$ (grade $k_B - k_A$ when $A \subset B$, zero otherwise; for
% vectors $a \rfloor (a \wedge b) = (a \cdot a)\, b - (a \cdot b)\, a$) is
% computed from the SVD of the cross-Gram matrix $Q_A^T M Q_B$: all $k_A$
% singular values must be significant, and the weight carries
% $\prod_i \sigma_i$. The *right contraction* is its mirror image.
fprintf('--- geometric algebra products ---\n');

va = e3.vector(1, 0, 0);
vb = e3.vector(0, 1, 0);
vc = e3.vector(0, 0, 1);

ab = va.gaOp(vb);
fprintf('a ^ b : grade %d | weight %g\n', ab.SubspaceDimensions, ab.Weight);
fprintf('a ^ b ^ c : weight (volume) = %g\n', va.gaOp(vb).gaOp(vc).Weight);
fprintf('a ^ a is the zero blade? %s\n', string(va.gaOp(va).Weight == 0));

volume3 = plane.gaOp(xvec);                % e1 ^ e2 ^ (2 e3)
fprintf('plane ^ (2 e3): grade %d | weight %g\n', volume3.SubspaceDimensions, volume3.Weight);

fprintf('a * a (scalar product) = %g\n', va.gaSp(va).Weight);
fprintf('a * (a ^ b) is zero (grades differ): %s\n', string(va.gaSp(ab).Weight == 0));
fprintf('plane * plane = %g  (= -w^2 for a 2-blade)\n', plane.gaSp(plane).Weight);

fprintf('a _| (a ^ b) = %s (= b)\n', fmtv(va.leftContraction(ab).toVector(), 6));
fprintf('(a ^ b) _| b = %s (= a)\n', fmtv(ab.rightContraction(vb).toVector(), 6));
fprintf('a _| c (orthogonal) weight = %g\n', va.leftContraction(vc).Weight);
zVolume = vc.leftContraction(volume3);
fprintf('z _| volume   : grade %d | weight %g\n', zVolume.SubspaceDimensions, round(zVolume.Weight, 12));
fprintf('plane _| volume: grade %d\n', plane.leftContraction(volume3).SubspaceDimensions);

fprintf('outer with itself: %g (zero blade)\n', plane.gaOp(plane).Weight);

%% 8. Involutions, inverses and duals
% Three sign involutions act on a grade-$k$ blade, mirroring the Clifford
% product structure:
%
%  Operation                                  Method               Factor
%  -----------------------------------------  -------------------  -------------
%  Reversion ~A = (-1)^(k(k-1)/2) A           gaReverse            (-1)^(k(k-1)/2)
%  Grade involution ^A = (-1)^k A             gaGradeInvolution    (-1)^k
%  Clifford conjugate A' = (-1)^(k(k+1)/2) A  gaCliffordConjugate  (-1)^(k(k+1)/2)
%  Inverse A^-1 = ~A / ||A||^2                gaInverse            undefined for null blades
%
% The *Hodge dual* $\star A$ is a blade of the $M$-orthogonal complement,
% oriented so that $A \wedge \star A$ is the pseudoscalar $I$ (up to weight
% and sign). The *complement* gives the same orthogonal complement, and the
% *undual* $A \rfloor I$ contracts onto the pseudoscalar.
fprintf('--- involutions, inverse, duals ---\n');

E4 = eye(4);
fprintf(' k | grade | reverse sign | grade involution | Clifford conj.\n');
involutionSigns = zeros(5, 3);
for k = 0:4
    blade = e4.subspace(E4(:, 1:k), 2.0);      % k = 0 gives the scalar 2
    involutionSigns(k + 1, :) = [blade.gaReverse().Weight, blade.gaGradeInvolution().Weight, ...
        blade.gaCliffordConjugate().Weight] / blade.Weight;
    fprintf(' %d |   %d   |      %+.0f      |        %+.0f        |      %+.0f\n', k, ...
        blade.SubspaceDimensions, involutionSigns(k + 1, :));
end

v2 = e4.vector(2, 0, 0, 0);
invV2 = v2.gaInverse();
fprintf('inverse of 2 e1 has basis %s weight %g\n', fmtv(invV2.BasisMatrix), invV2.Weight);
fprintf('check  (2 e1) * inverse = scalar %g\n', v2.gaSp(invV2).Weight);

planeXY = e3.subspace([I3(:, 1), I3(:, 2)]);
fprintf('Hodge dual of the xy-plane : %s\n', fmtv(planeXY.hodgeDual().toVector()));
fprintf('complement of the xy-plane : %s\n', fmtv(planeXY.complement().toVector()));
fprintf('undual weight, dual weight : %g %g\n', planeXY.gaUndual().Weight, planeXY.gaDual().Weight);
fprintf('dimension check: k + (n - k) = %d\n', planeXY.SubspaceDimensions + planeXY.DualSubspaceDimensions);
nDual = plane.hodgeDual();                       % the z-axis
fprintf('(plane ^ dual).Weight   : %g  (the pseudoscalar)\n', round(plane.gaOp(nDual).Weight, 12));

%% 9. Join, meet and factorisation
% Two subspaces $A$ and $B$ have a *join* (the span $A \vee B$) and a *meet*
% (the common directions $A \wedge B$). They are the lattice operations of
% the subspace lattice and satisfy the dimension formula
%
% $$\dim(A \vee B) + \dim(A \wedge B) = \dim A + \dim B .$$
%
% The *symmetric difference* is the part of the join orthogonal to the meet;
% its grade is $\dim(A \vee B) - \dim(A \wedge B)$. |factorOut| divides out a
% factor: if $A = B \wedge C$ then the quotient is $C$.
fprintf('--- join, meet, symmetric difference, factorisation ---\n');

% Two planes in R^3 meeting in a line
Pxy = e3.subspace([I3(:, 1), I3(:, 2)]);                       % xy-plane
Qtilt = e3.subspace([I3(:, 1), [0; 1; 1] / sqrt(2)]);

joinPQ = Pxy.join(Qtilt);
meetPQ = Pxy.meet(Qtilt);
fprintf('join grade: %d | meet grade: %d\n', joinPQ.SubspaceDimensions, meetPQ.SubspaceDimensions);
fprintf('dimension formula: %d = %d\n', joinPQ.SubspaceDimensions + meetPQ.SubspaceDimensions, ...
    Pxy.SubspaceDimensions + Qtilt.SubspaceDimensions);
fprintf('meet direction: %s\n', fmtv(meetPQ.BasisMatrix));
fprintf('symmetric difference grade: %d\n', Pxy.symmetricDifference(Qtilt).SubspaceDimensions);

% factorOut: A = B ^ C. Here the xy-plane factors as e1 ^ e2 = e1 ^ (quotient e2).
quotient = Pxy.factorOut(e3.vector(1, 0, 0));
fprintf('quotient of xy-plane by e1: %s\n', fmtv(quotient.toVector()));

% Lines and planes in general position
lineX = e3.subspace([1; 0; 0]);
lineY = e3.subspace([0; 1; 0]);
planeYZ = e3.subspace([0, 0; 1, 0; 0, 1]);

j1 = lineX.join(planeYZ);
m1 = lineX.meet(planeYZ);
fprintf('join(x-line, yz-plane) grade : %d  (the whole space)\n', j1.SubspaceDimensions);
fprintf('meet(x-line, yz-plane) grade : %d  (the origin: an x-axis and the yz-plane share only {0})\n', ...
    m1.SubspaceDimensions);
fprintf('meet(x-line, y-line) grade   : %d  (the origin)\n', lineX.meet(lineY).SubspaceDimensions);
fprintf('dimension formula check      : %d == %d\n', j1.SubspaceDimensions + m1.SubspaceDimensions, ...
    lineX.SubspaceDimensions + planeYZ.SubspaceDimensions);

%%
% The two planes and their meet.
figure('Name', 'Join and meet');
hold on;
drawPlane(Pxy, [0.12 0.47 0.71]);
drawPlane(Qtilt, [1 0.5 0.05]);
d = meetPQ.BasisMatrix(:, 1);
tLine = [-1.6, 1.6];
plot3(tLine * d(1), tLine * d(2), tLine * d(3), 'k', 'LineWidth', 3);
xlim([-1.3, 1.3]); ylim([-1.3, 1.3]); zlim([-1.3, 1.3]);
view(3); grid on;
title('Two planes whose meet is a line');
legend({'xy-plane', 'tilted plane', 'meet (a line)'}, 'Location', 'northwest');
hold off;

%% 10. Blade arithmetic: when is a sum of blades a blade?
% Adding blades is only sometimes allowed. The sum of two $k$-blades is a
% $k$-blade exactly when they are *parallel* (same span, possibly different
% weights; the weights then add with the orientation sign
% $\mathrm{sign}\det(Q_A^T Q_B)$) or, trivially, in the grades
% $k = 0, 1, n-1, n$ where every $k$-vector is a blade. The library enforces
% this and raises an error otherwise.
fprintf('--- blade arithmetic ---\n');

sumParallel = plane + e3.subspace([2, 0; 0, 3; 0, 0]);   % same span: weights add
fprintf('weight of sum of parallel planes: %g\n', round(sumParallel.Weight, 12));

u1 = e3.subspace(I3(:, 1));
u2 = e3.subspace(I3(:, 2));
vSum = u1 + u2;                         % grade 1: vector sum
fprintf('e1 + e2 -> %s  weight %.12f\n', fmtv(vSum.toVector()), vSum.Weight);

% Grade n-1 is special in R^3: every bivector is a blade, so xy-plane + yz-plane works.
yzPlane = e3.subspace([0, 0; 1, 0; 0, 1]);
mixedSum = plane + yzPlane;
fprintf('xy-plane + yz-plane (grade n-1): grade %d | weight %.12f = |(e1 - e3) ^ e2|\n', ...
    mixedSum.SubspaceDimensions, mixedSum.Weight);

% In R^4 the grade-2 sum e1^e2 + e3^e4 is not a blade: the library raises nuga:RuntimeError.
try
    e4.basisSubspace(1, 2) + e4.basisSubspace(3, 4); %#ok<VUNUS>
catch err
    sumError = err;
    fprintf('e12 + e34 in R^4 raises %s: %s\n', err.identifier, err.message);
end

%% 11. Projections, reflections and rejections
% For a subspace $A$ with basis $Q$ and Gram matrix $G = Q^T M Q$, the metric
% projection is
%
% $$P_A = Q\, G^{+}\, Q^{T} M, \qquad R_A = 2 P_A - I,$$
%
% where $G^+$ is the pseudo-inverse. $P_A$ is idempotent and $M$-self-adjoint;
% in the Euclidean case it reduces to $Q Q^T$. |projectVector| and
% |rejectVector| split a vector into $P v$ and $(I - P) v$, and
% |reflectVector| applies $R_A$, the *reflection in the subspace* $A$: it
% fixes $A$ pointwise and negates the orthogonal complement (a mirror when
% $A$ is a hyperplane). These formulas hold in any metric, so the same API
% works in Minkowski space.
%
% A reflection in the *hyperplane with normal* $n$ is the Householder map
%
% $$H(n)\, x = x - \frac{2 \langle n, x \rangle_M}{\langle n, n \rangle_M}\, n ,$$
%
% an isometry with $H(n)^2 = I$, the building block of all versors (Part V).
% Blades expose it as |reflectInHyperPlane| and |projectOnHyperPlane|.
fprintf('--- projection, rejection, reflection in R^2 ---\n');

e2 = nuga.EuclideanQuadraticSpace.euclidean(2);
lineYX = e2.subspace([1; 1]);       % the line y = x
vv = [2; 0];
proj = lineYX.projectVector(vv);
rej = lineYX.rejectVector(vv);
refl = lineYX.reflectVector(vv);
fprintf('projection  P v = %s\n', fmtv(proj));
fprintf('rejection   (I-P) v = %s\n', fmtv(rej));
fprintf('reflection  (2P-I) v = %s\n', fmtv(refl));
fprintf('P v + (I-P) v = v: %s\n', string(norm(proj + rej - vv) < 1e-12));
Pm = lineYX.getProjectionMatrix();
fprintf('P is idempotent: %s\n', string(norm(Pm * Pm - Pm, 'fro') < 1e-12));

%%
% Projection and reflection matrices in $\mathbf{R}^3$.
fprintf('--- projection and reflection matrices in R^3 ---\n');

diagLine = e3.subspace([1; 1; 0]);    % the diagonal line in the xy-plane
p3 = [3; 1; 2];
pj = diagLine.projectVector(p3);
rj = diagLine.rejectVector(p3);
fprintf('projection  : %s\n', fmtv(pj));
fprintf('rejection   : %s\n', fmtv(rj));
fprintf('sum matches : %s\n', string(norm(pj + rj - p3) < 1e-12));
fprintf('reflection in line  : %s\n', fmtv(diagLine.reflectVector(p3)));
fprintf('reflection in plane : %s  (mirror in the xy-plane)\n', fmtv(plane.reflectVector(p3)));
disp('projection matrix P:');
disp(round(plane.getProjectionMatrix(), 6) + 0);
disp('reflection matrix R = 2P - I:');
disp(round(plane.getReflectionMatrix(), 6) + 0);

%%
% The same projection in the Minkowski plane. The line spanned by $(2, 1)$
% has $q = 4 - 1 = 3 > 0$ (spacelike); the residual of the projection is
% $M$-orthogonal to it.
fprintf('--- the same projection in the Minkowski plane ---\n');

spacelike = mink2.subspace([2; 1]);
wPt = [0; 1];
pz = spacelike.projectVector(wPt);
resid = wPt - pz;
fprintf('projection of (0,1) onto the spacelike line: %s\n', fmtv(pz));
fprintf('projection is idempotent: %s\n', string(norm(spacelike.projectVector(pz) - pz) < 1e-12));
fprintf('residual is M-orthogonal to the line: %s\n', ...
    string(abs(mink2.innerProduct(resid, [2; 1])) < 1e-12));

figure('Name', 'Projection in R^2');
hold on;
plot([-2.5, 2.5], [-2.5, 2.5], 'k--');
arrowSet = {vv, proj, rej, refl};
arrowLabels = {'v', 'P v', '(I-P) v', 'R v'};
arrowRgb = {[0.12 0.47 0.71], [0.17 0.63 0.17], [1 0.5 0.05], [0.84 0.15 0.16]};
for k = 1:4
    vec = arrowSet{k};
    quiver(0, 0, vec(1), vec(2), 0, 'Color', arrowRgb{k}, 'LineWidth', 2, 'MaxHeadSize', 0.3);
    text(1.08 * vec(1), 1.08 * vec(2), arrowLabels{k}, 'Color', arrowRgb{k});
end
axis equal; xlim([-0.5, 2.8]); ylim([-1.2, 2.5]);
title('Projection, rejection and reflection in the line y = x');
legend({'line A (y = x)'}, 'Location', 'northwest');
hold off;

%%
% A hyperplane reflection is an isometry and an involution.
fprintf('--- hyperplane reflection is an isometry ---\n');

nMirror = [1; 1; 0];
mirrored = plane.reflectInHyperPlane(nMirror);
disp('plane reflected in hyperplane x+y=0:');
disp(round(mirrored.BasisMatrix, 6) + 0);
fprintf('H(n) H(n) = I: %s\n', string(mirrored.reflectInHyperPlane(nMirror).isSameSpan(plane)));

%% 12. Principal angles and distances
% For two subspaces $A$ and $B$ of equal grade $k$, the *principal angles*
% $0 \le \theta_1 \le \cdots \le \theta_k \le \pi/2$ are the Bjorck-Golub
% angles: $\theta_i = \arccos \sigma_i$ of the singular values of
% $Q_A^T Q_B$ (the library uses the metric-aware form
% $G_A^{-1/2} (Q_A^T M Q_B) G_B^{-1/2}$ when the metric is not Euclidean,
% which also allows different grades). They give the family of subspace
% distances
%
% $$d_{gap} = \sin\theta_k, \qquad d_{ch} = \Big(\sum_i \sin^2\theta_i\Big)^{1/2}, \qquad d_{geo} = \Big(\frac{1}{m} \sum_i \theta_i^2\Big)^{1/2},$$
%
% plus |getBladeDistance|, which includes the weights,
%
% $$\|A - B\|^2 = w_A^2 + w_B^2 - 2\, s\, w_A w_B \prod_i \cos\theta_i, \qquad s = \mathrm{sign}\det(Q_A^T Q_B),$$
%
% computed without cancellation through $u_i = 2 \sin^2(\theta_i / 2)$.
% Principal angles are invariant under isometries applied to both
% subspaces.
fprintf('--- principal angles and distances: an exact 30-degree tilt ---\n');

rot30 = e3.rotation(e3.subspace(I3(:, 2:3)), pi / 6);   % 30 deg in the yz-plane
tilted = rot30.mapSubspace(plane);
tiltAngles = plane.getPrincipalAngles(tilted);
tiltDistances = [plane.getGapDistance(tilted), plane.getChordalDistance(tilted), ...
    plane.getGeodesicDistance(tilted)];
fprintf('angles to tilted plane: %s\n', fmtv(tiltAngles, 6));
fprintf('gap / chordal / geodesic: %.6f %.6f %.6f\n', tiltDistances);
fprintf('blade distance        : %.6f\n', plane.getBladeDistance(tilted));
fprintf('volume overlap        : %.6f  (= cos 30 deg)\n', plane.getVolumeOverlap(tilted));

%%
% Principal angles of two random planes in $\mathbf{R}^4$, and their
% invariance under a common orthogonal map.
fprintf('--- principal angles on random planes, and invariance ---\n');

A2 = e4.subspace(randn(rs, 4, 2));
B2 = e4.subspace(randn(rs, 4, 2));

angles2 = A2.getPrincipalAngles(B2);
fprintf('principal angles (rad): %s\n', fmtv(angles2));
fprintf('principal angles (deg): %s\n', fmtv(rad2deg(angles2), 2));
fprintf('gap       : %.4f\n', A2.getGapDistance(B2));
fprintf('chordal   : %.4f\n', A2.getChordalDistance(B2));
fprintf('geodesic  : %.4f = sqrt(mean(theta^2)): %.4f\n', A2.getGeodesicDistance(B2), sqrt(mean(angles2.^2)));
fprintf('blade dist: %.4f | volume overlap: %.4f\n', A2.getBladeDistance(B2), A2.getVolumeOverlap(B2));

R4 = e4.randomOrthonormalMatrix(rs);
RA = e4.similitudeFromIsometryMatrix(R4, 1.0).mapSubspace(A2);
RB = e4.similitudeFromIsometryMatrix(R4, 1.0).mapSubspace(B2);
fprintf('angles invariant under a common orthogonal map: %s\n', ...
    string(norm(RA.getPrincipalAngles(RB) - angles2) < 1e-10));
fprintf('Frechet variance of {A, B} about A: %.6f\n', A2.getFrechetVariance({A2, B2}));

%% 13. Interpolation and the Karcher mean on the Grassmannian
% The set of $k$-dimensional subspaces of $\mathbf{R}^n$ is the *Grassmann
% manifold*. Its geodesics are computed from the SVD
% $Q_A^T Q_B = U \Sigma V^T$: align the frames ($U' = Q_A U$,
% $W = Q_B V - Q_A U \Sigma$) and rotate each principal plane by
% $t \theta_j$. |slerp(target, t)| walks this path; the weight is
% interpolated geometrically,
% $|w(t)| = \exp((1-t) \log|w_A| + t \log|w_B|)$, and the orientation may
% flip at $t = 1/2$ when the blades point against each other.
%
% |getKarcherMean(subspaces)| computes the intrinsic (Riemannian) mean by
% gradient descent: at the current $Q$ form the tangent vectors
% $\log_Q(P_j) = U \arctan(S) V^T$ (thin SVD of the projection residual),
% average them, and step along $\exp_Q$ of the mean until the update falls
% below the convergence tolerance.
%
% Lines through the origin in $\mathbf{R}^3$ are grade-1 subspaces. Their
% unit directions lie on the sphere $S^2$, so the geodesics are great-circle
% arcs.
fprintf('--- slerp between two lines ---\n');

Lx = e3.subspace([1; 0; 0]);
Ly = e3.subspace([0; 1; 0]);
slerpTimes = [0, 0.25, 0.5, 0.75, 1];
slerpDirections = zeros(3, numel(slerpTimes));
for k = 1:numel(slerpTimes)
    Lt = Lx.slerp(Ly, slerpTimes(k));
    slerpDirections(:, k) = Lt.BasisMatrix;
    fprintf('t = %4.2f:  direction = %s\n', slerpTimes(k), fmtv(Lt.BasisMatrix));
end

lineDirs = randn(rs, 3, 5);
lines5 = cell(1, 5);
for k = 1:5
    lines5{k} = e3.subspace(lineDirs(:, k));
end
lineA = lines5{1};
lineB = lines5{2};

geoTimes = linspace(0, 1, 40);
geoPath = cell(1, numel(geoTimes));
for k = 1:numel(geoTimes)
    geoPath{k} = lineA.slerp(lineB, geoTimes(k));
end
meanLine = lineA.getKarcherMean(lines5);
fprintf('Karcher mean direction: %s | grade %d\n', fmtv(meanLine.BasisMatrix), meanLine.SubspaceDimensions);
fprintf('Frechet variance about the mean: %.6f\n', meanLine.getFrechetVariance(lines5));
fprintf('slerp endpoints reproduce the inputs: %s %s\n', ...
    string(lineA.slerp(lineB, 0.0).isSameSpan(lineA)), string(lineA.slerp(lineB, 1.0).isSameSpan(lineB)));

% Karcher mean of two nearby lines: equidistant from both
Lz = e3.subspace([0.9; 0.35; 0.2]);
mean2 = Lx.getKarcherMean({Lx, Lz});
mean2Angles = [mean2.getPrincipalAngles(Lx), mean2.getPrincipalAngles(Lz)];
fprintf('mean of (1,0,0) and (0.9,0.35,0.2)/|.|: %s\n', fmtv(mean2.BasisMatrix));
fprintf('angles of mean to both inputs: %.4f %.4f\n', mean2Angles);

%%
% On the sphere of unit directions, the slerp path is a great-circle arc and
% the Karcher mean sits among the input lines. Each line is drawn on the
% hemisphere of the first input.
ref = lineA.BasisMatrix(:, 1);
pathPts = zeros(3, numel(geoPath));
for k = 1:numel(geoPath)
    pathPts(:, k) = unitDir(geoPath{k}, ref);
end
inputPts = zeros(3, numel(lines5));
for k = 1:numel(lines5)
    inputPts(:, k) = unitDir(lines5{k}, ref);
end
meanPt = unitDir(meanLine, ref);

[sx, sy, sz] = sphere(30);
figure('Name', 'Grassmannian of lines');
mesh(sx, sy, sz, 'EdgeColor', [0.8 0.8 0.8], 'FaceColor', 'none');
hold on;
plot3(pathPts(1, :), pathPts(2, :), pathPts(3, :), 'Color', [0.12 0.47 0.71], 'LineWidth', 2.5);
scatter3(inputPts(1, :), inputPts(2, :), inputPts(3, :), 40, [0.5 0.5 0.5], 'filled');
scatter3(meanPt(1), meanPt(2), meanPt(3), 160, [0.84 0.15 0.16], 'p', 'filled');
axis equal; view(3);
title('Grassmannian of lines = sphere: geodesic and intrinsic mean');
legend({'', 'slerp geodesic', 'input lines', 'Karcher mean'}, 'Location', 'northwest', 'FontSize', 8);
hold off;

%% 14. Constrained least squares and alignment
% A subspace $A = \mathrm{span}(Q)$ can serve as the solution set of a
% least-squares problem. Writing $x = Q z$, the problem becomes
% $\min_z \|(A Q) z - b\|^2$, so every solution lies in the subspace:
% |solveConstrainedLeastSquares| solves it, and
% |solveConstrainedTotalLeastSquares| the total-least-squares variant with
% errors in $A$ as well.
%
% *Alignment* rotates the basis of a subspace onto the standard basis by a
% sequence of Householder reflections (|alignWithBasis|); the returned
% similitude maps the input onto the aligned blade.
fprintf('--- constrained least squares ---\n');

planeXYc = e3.subspace([I3(:, 1), I3(:, 2)]);
Amat = randn(rs, 6, 3);
bvec = randn(rs, 6, 1);

xFree = Amat \ bvec;
xCon = planeXYc.solveConstrainedLeastSquares(Amat, bvec);
fprintf('unconstrained solution: %s\n', fmtv(xFree));
fprintf('constrained solution  : %s | z component = %g\n', fmtv(xCon), round(xCon(3), 12) + 0);

xTls = planeXYc.solveConstrainedTotalLeastSquares(Amat, bvec);
fprintf('constrained total LS  : %s\n', fmtv(xTls));

%%
% Alignment onto the standard basis.
fprintf('--- alignment onto the standard basis ---\n');

Ab = e3.subspace(randn(rs, 3, 2));
[aligned, Sal] = Ab.alignWithBasis(2);
disp('aligned basis:');
disp(round(aligned.BasisMatrix, 6) + 0);
fprintf('aligned weight equals input weight: %s\n', string(abs(abs(aligned.Weight) - abs(Ab.Weight)) < 1e-12));
fprintf('similitude maps the input onto the aligned blade: %s\n', string(Sal.mapSubspace(Ab).isSameSpan(aligned)));

%% 15. Fitting subspaces, flats and spheres to point clouds
% Three fitting tools cover the usual cases. Points are passed as the
% columns of a matrix (or as a cell array of vectors).
%
% * |subspaceFromPoints(points, k)|: the best-fit linear subspace *through
%   the origin*, from the leading $k$ singular vectors of the data
%   (orthogonal regression, the Eckart-Young theorem). No centring.
% * |getAffineFlatAttitudeCenter(points)| and
%   |nuga.geometry.AffineSubspace.createFromPoints(...)|: the best-fit
%   *affine* flat, centred at the centroid, then the leading singular
%   directions of the centred data. This is affine PCA (Section 49).
% * |getSubspaceSphere(points)|: the algebraic sphere through points. The
%   equation $\|p_i - c\|^2 = r^2$ is linearised by subtracting the equation
%   of $p_0$, $2 (p_i - p_0)^T (c - p_0) = \|p_i\|^2 - \|p_0\|^2$, and solved
%   in the least-squares sense on the differences $p_i - p_0$.
fprintf('--- fitting a plane to noisy points ---\n');

rsFit = RandStream('mt19937ar', 'Seed', 7);
xyFit = -1 + 2 * rand(rsFit, 2, 50);
noisyPts = [xyFit; zeros(1, 50)] + 1e-3 * randn(rsFit, 3, 50);

fitPlane = e3.subspaceFromPoints(noisyPts, 2);    % best 2-subspace through the (near-zero-mean) points
fprintf('max principal angle between fit and xy-plane: %.3e rad\n', fitPlane.getMaxPrincipalAngle(plane));

rotXY = e3.rotation(e3.subspace(I3(:, 1:2)), pi / 6);    % rotation about the z-axis
movedFit = rotXY.mapSubspace(fitPlane);
fprintf('same angle after rotating about z:            %.3e rad\n', movedFit.getMaxPrincipalAngle(plane));

%%
% The fitted plane against the true plane.
figure('Name', 'Fitted plane');
scatter3(noisyPts(1, :), noisyPts(2, :), noisyPts(3, :), 22, [0.12 0.47 0.71], 'filled');
hold on;
[XX, YY] = meshgrid([-1.2, 1.2]);
surf(XX, YY, 0 * XX, 'FaceColor', [0.17 0.63 0.17], 'FaceAlpha', 0.4, 'EdgeColor', 'none');
Qfit = fitPlane.BasisMatrix;
surf(Qfit(1, 1) * XX + Qfit(1, 2) * YY, Qfit(2, 1) * XX + Qfit(2, 2) * YY, ...
    Qfit(3, 1) * XX + Qfit(3, 2) * YY, 'FaceColor', [0.84 0.15 0.16], 'FaceAlpha', 0.55, 'EdgeColor', 'none');
xlabel('x'); ylabel('y'); zlabel('z');
title(sprintf('Fitted plane vs true plane: max principal angle %.1e rad', fitPlane.getMaxPrincipalAngle(plane)));
legend({'noisy points', 'true plane', 'fitted plane'}, 'Location', 'northwest');
view(-60, 18);
hold off;

%%
% Affine against linear fit, for a plane that misses the origin.
fprintf('--- affine vs linear fit: a plane that misses the origin ---\n');

N = 200;
xyAff = -2 + 4 * rand(rs, 2, N);
zAff = 0.3 * xyAff(1, :) - 0.2 * xyAff(2, :) + 0.5 + 0.05 * randn(rs, 1, N);
XAff = [xyAff; zAff];

exactNormal = [0.3; -0.2; -1.0] / norm([0.3; -0.2; -1.0]);

affinePlane = nuga.geometry.AffineSubspace.createFromPoints(e3, XAff, 2);
affineNormal = affinePlane.LinearSubspaceBase.hodgeDual().toVector();
affineNormal = affineNormal / norm(affineNormal);
fprintf('affine fit: origin = %s | subspace dim %d\n', fmtv(affinePlane.Origin, 3), affinePlane.SubspaceDimension);
fprintf('affine normal   = %s\n', fmtv(abs(affineNormal)));
fprintf('exact |normal|  = %s\n', fmtv(abs(exactNormal)));

linearFit = e3.subspaceFromPoints(XAff, 2);
linearNormal = linearFit.hodgeDual().toVector();
linearNormal = linearNormal / norm(linearNormal);
fprintf('linear fit (through origin) normal = %s   <- biased by the offset\n', fmtv(abs(linearNormal)));

[~, centroid] = e3.getAffineFlatAttitudeCenter(XAff);
fprintf('centroid: %s\n', fmtv(centroid, 3));
fprintf('distance of the fitted flat from the origin: %.4f | exact 0.5 / sqrt(1.13) = %.4f\n', ...
    abs(affineNormal' * centroid), 0.5 / sqrt(1.13));

%%
% Spheres through points.
fprintf('--- spheres through points ---\n');

% Sphere through four points: the centre and radius are recovered exactly.
centerTrue = [1; -0.5; 2];
radiusTrue = 2.0;
dirsS = randn(rs, 3, 4);
dirsS = dirsS ./ vecnorm(dirsS);
spherePts = centerTrue + radiusTrue * dirsS;
[~, cFit, rFit] = e3.getSubspaceSphere(spherePts);
fprintf('fitted centre: %s (true %s)\n', fmtv(cFit, 6), fmtv(centerTrue));
fprintf('fitted radius: %g (true %g)\n', round(rFit, 6), radiusTrue);

% Four points on the unit sphere: least-squares centre at the origin, radius 1.
[sphereDir, sphereC, sphereR] = e3.getSubspaceSphere([1, 0, 0, -1; 0, 1, 0, 0; 0, 0, 1, 0]);
fprintf('sphere direction blade: grade %d\n', sphereDir.SubspaceDimensions);
fprintf('least-squares centre    : %s  radius %g\n', fmtv(sphereC, 6), round(sphereR, 6));
[~, centroid2] = e3.getAffineFlatAttitudeCenter(noisyPts);
fprintf('centroid of the noisy cloud: %s\n', fmtv(centroid2, 3));

%%
% The affine plane fitted to the noisy samples.
figure('Name', 'Affine plane fit');
scatter3(XAff(1, :), XAff(2, :), XAff(3, :), 8, [0.5 0.5 0.5], 'filled', 'MarkerFaceAlpha', 0.6);
hold on;
[gx, gy] = meshgrid([-2, 2]);
surf(gx, gy, 0.3 * gx - 0.2 * gy + 0.5, 'FaceColor', [0.12 0.47 0.71], 'FaceAlpha', 0.35, 'EdgeColor', 'none');
view(3); grid on;
title('Affine plane fitted to noisy samples');
legend({'noisy samples', 'plane'}, 'Location', 'northwest');
hold off;

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end

function flags = sameness(a, b)
%SAMENESS Names of the five sameness predicates that hold for blades a and b.
names = {'same span', 'same oriented span', 'same subspace', 'negative', 'same unoriented'};
values = [a.isSameSpan(b), a.isSameOrientedSpan(b), a.isSameSubspace(b), ...
    a.isNegativeSubspace(b), a.isSameUnorientedSubspace(b)];
flags = names(values);
end

function s = tiltedPlane(space4, t1, t2)
%TILTEDPLANE Plane of R^4 spanned by cos(t1) e1 + sin(t1) e3 and cos(t2) e2 + sin(t2) e4.
E = eye(4);
s = space4.subspace([cos(t1) * E(:, 1) + sin(t1) * E(:, 3), cos(t2) * E(:, 2) + sin(t2) * E(:, 4)]);
end

function drawPlane(subspace, color)
%DRAWPLANE Draw the square [-1.2, 1.2]^2 of a plane through the origin.
[Xg, Yg] = meshgrid([-1.2, 1.2]);
q = subspace.BasisMatrix;
surf(Xg * q(1, 1) + Yg * q(1, 2), Xg * q(2, 1) + Yg * q(2, 2), Xg * q(3, 1) + Yg * q(3, 2), ...
    'FaceColor', color, 'FaceAlpha', 0.25, 'EdgeColor', 'none');
end

function q = unitDir(sub, ref)
%UNITDIR Unit direction of a line, on the hemisphere of ref.
q = sub.BasisMatrix(:, 1);
if q' * ref < 0
    q = -q;
end
end
