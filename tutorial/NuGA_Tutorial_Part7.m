%% NuGA Tutorial, Part VII: Projective, conformal and affine geometry
% Sections 40-49 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions.
%
% Three models of Euclidean geometry sit on top of the quadratic-space
% machinery, in the package |nuga.geometry|:
%
% * *Projective geometry (PGA)* over a Galilean space represents points,
%   lines and planes, and expresses rigid motions as *motors*. A motor is a
%   versor, a product of reflections, so it composes and interpolates.
% * *Conformal geometry (CGA)* over a Minkowski space represents points,
%   circles and spheres as blades, and includes inversions, which send
%   circles to circles.
% * *Affine subspaces* are the classical flats: an origin plus a linear
%   part, with least-squares fitting and intersection.
%
% Here |PGaGeometricSpace| and |CanonicalCGaGeometricSpace| are created from
% the Euclidean space |e3|. Their objects are subspaces, and the methods of
% Part II apply to them unchanged.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part7'))));
end
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);

%% 40. PGA points, lines, planes and incidence
% |nuga.geometry.PGaGeometricSpace.create(n)| works over the *Galilean* space
% $\mathrm{diag}(1, \dots, 1, 0)$ of dimension $n + 1$: the degenerate basis
% vector $e_0$ (the last coordinate) is the plane at infinity. A
% *hyperplane* is a vector,
%
% $$\pi = n + \delta\, e_0 \quad \mathrm{represents} \quad n \cdot x + \delta = 0,$$
%
% and a *point* is the $n$-blade of the hyperplanes through it,
% $(e_1 - p_1 e_0) \wedge \cdots \wedge (e_n - p_n e_0)$. Points and planes
% are Hodge duals of each other, and incidence ("the point lies on the
% plane") is a containment test between blades. All motions are similitudes
% of the Galilean space applied with |mapSubspace|.
%
% A PGA point is the blade of the $n$ planes through it, so its Euclidean
% coordinates are not stored directly. They are recovered by solving
% $\mathbf{n}_j \cdot \mathbf{x} + d_j = 0$ over the planes
% $(\mathbf{n}_j, d_j)$ in the point's basis; the local function |pgaXyz|
% does this.
%
% _Sign convention._ PGA writes the plane as $n \cdot x + \delta = 0$; the
% CGA dual plane $n + \delta e_\infty$ is $n \cdot x = \delta$. The two
% $\delta$'s differ by a sign.
fprintf('--- PGA: points, lines, planes, incidence ---\n');

pga = nuga.geometry.PGaGeometricSpace.create(e3);

p = pga.point([1; 2; 3]);
pCoordinates = pgaXyz(p);
fprintf('point grade: %d | coordinates: %s\n', p.SubspaceDimensions, fmtv(pCoordinates, 6));
plZ3 = pga.hyperPlane([0; 0; 1], -3.0);       % plane n.x + d = 0, i.e. z = 3
ln = pga.line([1; 2; 3], [0; 0; 1]);
fprintf('line grade: %d | plane grade: %d\n', ln.SubspaceDimensions, plZ3.SubspaceDimensions);
fprintf('p lies on the plane z = 3: %s\n', string(p.contains(plZ3)));
fprintf('p lies on the vertical line through (1,2,3): %s\n', string(p.contains(ln)));
originPt = pga.point(zeros(3, 1));
fprintf('origin lies on that line: %s | on the plane z = 3: %s\n', string(originPt.contains(ln)), ...
    string(originPt.contains(plZ3)));

%%
% Planes as vectors, duality and motions.
fprintf('--- PGA: planes as vectors, duality, motions ---\n');

planeZ = pga.hyperPlane([0; 0; 1], -2.0);      % z - 2 = 0
fprintf('plane z=2 as a vector (n; delta): %s\n', fmtv(planeZ.toVector()));

trPga = pga.translation([0; 0; 3]);
translatedPlane = trPga.mapSubspace(planeZ);
fprintf('translated to z=5: %s\n', fmtv(translatedPlane.toVector()));

reflPga = pga.pointReflection([1; 1; 1]);
reflectedOrigin = reflPga.mapSubspace(originPt);
fprintf('point reflection x -> 2p - x: %s\n', string(reflectedOrigin.isSameSpan(pga.point([2; 2; 2]))));

linePga = pga.line([0; 0; 0], [1; 0; 0]);
xAxisText = linePga.toGaText();
fprintf('the x-axis as a blade: grade %d | ga text: %s\n', linePga.SubspaceDimensions, xAxisText);

% incidence: a point is ON a plane when the point-blade contains the plane-blade
ptOn = pga.point([1; 1; 2]);
ptOff = pga.point([1; 1; 3]);
fprintf('is (1,1,2) on z=2: %s  is (1,1,3): %s\n', string(ptOn.contains(planeZ)), string(ptOff.contains(planeZ)));

%% 41. Motors: rigid motions, logarithms, interpolation and dual quaternions
% A motor $M$ acts on points by $M(p) = M p \tilde{M}$. Rotations and
% translations are motors, and so is their composition. |compose| applies
% its argument first, so |T.compose(R)| means "rotate with $R$, then
% translate with $T$". A *screw motion* adds a climb along the rotation
% axis.
%
% PGA exposes the motor API: |motorFromBivector| and |bivectorFromMotor|
% (the exponential/logarithm pair on the Galilean Lie algebra),
% |motorInterpolate| ($\exp(t \log(B A^{-1})) A$, motion interpolation),
% |screwMotion3d| (rotation about an axis, then translation along it),
% |motorLookAt3d| (camera placement), |lineReflection3d|, |glideReflection|,
% and |motorFromDualQuaternion3d| for dual-quaternion pipelines.
fprintf('--- motors: composition and screw motion ---\n');

origin = zeros(3, 1);
zAxis = [0; 0; 1];
R90 = pga.euclideanRotationAroundAxis3d(origin, zAxis, pi / 2);
Tx = pga.translation([1; 0; 0]);
MRt = Tx.compose(R90);                           % rotate first, then translate
x0 = pga.point([1; 0; 0]);
motorImage = pgaXyz(MRt.mapSubspace(x0));
fprintf('M(1,0,0) = %s (expected (1,1,0))\n', fmtv(motorImage, 6));

screw = pga.screwMotion3d(origin, zAxis, pi / 2, 0.5);
screwImage = pgaXyz(screw.mapSubspace(x0));
fprintf('screw motion moves (1,0,0) to %s (expected (0,1,0.5))\n', fmtv(screwImage, 6));

%%
% A unit cube centred at $(2, 0, 0)$ and its image under one motor.
[ca, cb, cc] = ndgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]);
cubeCorners = [2 + ca(:), cb(:), cc(:)]';
cubeEdges = zeros(0, 2);
for i1 = 1:8
    for i2 = i1 + 1:8
        if nnz(cubeCorners(:, i1) ~= cubeCorners(:, i2)) == 1
            cubeEdges(end + 1, :) = [i1, i2]; %#ok<SAGROW>
        end
    end
end
MCube = Tx.compose(pga.euclideanRotationAroundAxis3d(origin, zAxis, pi / 3));
movedCorners = zeros(3, 8);
for k = 1:8
    movedCorners(:, k) = pgaXyz(MCube.mapSubspace(pga.point(cubeCorners(:, k))));
end
figure('Name', 'Motor on a cube');
hold on;
for k = 1:size(cubeEdges, 1)
    e = cubeEdges(k, :);
    plot3(cubeCorners(1, e), cubeCorners(2, e), cubeCorners(3, e), 'Color', [0 0.45 0.74], 'LineWidth', 2);
    plot3(movedCorners(1, e), movedCorners(2, e), movedCorners(3, e), 'Color', [0.84 0.15 0.16], 'LineWidth', 2);
end
plot3(0, 0, 0, 'k.', 'MarkerSize', 12);
xlim([-1, 3.5]); ylim([-2, 2]); zlim([-1, 1]);
view(3); grid on;
title('Cube (blue) and its image under one motor (red)');
hold off;

%%
% Motor logarithms and interpolation. A motor is the exponential of a PGA
% bivector.
fprintf('--- motor logarithms and interpolation ---\n');

Bm = pga.bivectorFromMotor(MRt);
MBack = pga.motorFromBivector(Bm);
motorRoundTrip = norm(pgaXyz(MBack.mapSubspace(x0)) - motorImage) < 1e-12;
fprintf('motor -> bivector -> motor acts the same on a point: %s\n', string(motorRoundTrip));
fprintf('rigid motion has a logarithm: %s\n', string(MRt.hasBivectorLogarithm()));

% Interpolation between the identity and the motor.
identityMotor = pga.euclideanRotationAroundAxis3d(origin, zAxis, 0.0);
interpolatedImages = zeros(3, 3);
interpolationTimes = [0, 0.5, 1];
for k = 1:3
    midMotor = pga.motorInterpolate(identityMotor, MRt, interpolationTimes(k));
    interpolatedImages(:, k) = pgaXyz(midMotor.mapSubspace(x0));
    fprintf('t = %g: image of (1,0,0) = %s\n', interpolationTimes(k), fmtv(interpolatedImages(:, k)));
end

%%
% Look-at and glide-reflection motors. A look-at motor places a frame at the
% position and aims it at the target; a glide reflection mirrors in a plane,
% then slides along it.
fprintf('--- look-at and glide-reflection motors ---\n');

position = [0; -3; 1];
lookTarget = [0; 0; 0];
look = pga.motorLookAt3d(position, lookTarget, [0; 0; 1]);
lookOrigin = pgaXyz(look.mapSubspace(pga.point(origin)));
fprintf('look-at motor maps the origin to: %s | position: %s\n', fmtv(lookOrigin, 6), fmtv(position));

glide = pga.glideReflection([0; 0; 1], 0.0, [1; 0; 0]);
fprintf('glide reflection z=0 + translate x: reflections = %d\n', glide.Count);
glideImage = pgaXyz(glide.mapSubspace(pga.point([0.5; 0; 0])));
fprintf('it fixes the plane z=0 (pointwise up to the slide): %s\n', fmtv(glideImage));

%%
% Dual quaternions: a rotation by 0.8 rad about $z$ followed by a
% translation (quaternions in $(w, x, y, z)$ order).
fprintf('--- dual quaternions ---\n');

qRot = [cos(0.4); 0; 0; sin(0.4)];
dq = nuga.geometry.DualQuaternion.fromRotationTranslation(qRot, [1; 0; 0]);
MDq = pga.motorFromDualQuaternion3d(dq);
RQ = pga.euclideanRotationFromQuaternion3d(qRot);
rotatedThenTranslated = Tx.compose(RQ);
translatedThenRotated = RQ.compose(Tx);
dqImage = pgaXyz(MDq.mapSubspace(x0));
trImage = pgaXyz(rotatedThenTranslated.mapSubspace(x0));
rtImage = pgaXyz(translatedThenRotated.mapSubspace(x0));
fprintf('dual quaternion motor image of (1,0,0): %s\n', fmtv(dqImage, 6));
fprintf('T . R image of (1,0,0):                %s\n', fmtv(trImage, 6));
fprintf('R . T image of (1,0,0):                %s\n', fmtv(rtImage, 6));
fprintf('dual quaternion matches rotate-then-translate: %s\n', string(norm(dqImage - trImage) < 1e-12));

%% 42. Forward kinematics of a planar two-link arm
% For links of length $L_1$ and $L_2$, with joint angles $\theta_1$ and
% $\theta_2$, the end point is
%
% $$p = \big(L_1 \cos\theta_1 + L_2 \cos(\theta_1 + \theta_2),\ L_1 \sin\theta_1 + L_2 \sin(\theta_1 + \theta_2)\big).$$
%
% Each joint is a rotation motor about the $z$-axis through the origin, and
% each link is a translation. Composing the four motors,
% $M = R_1 T_1 R_2 T_2$, and applying the result to the origin gives $p$.
% The partial products give the elbow position.
fprintf('--- forward kinematics of a two-link arm ---\n');

L1 = 1.0;
L2 = 0.7;
armAngles = [0.3, 0.5; 1.2, -0.7; -2.0, 2.5];
armWorst = 0;
for k = 1:size(armAngles, 1)
    [elbowM, endM] = forwardKinematics(pga, L1, L2, armAngles(k, 1), armAngles(k, 2));
    [elbowA, endA] = analyticArm(L1, L2, armAngles(k, 1), armAngles(k, 2));
    armWorst = max([armWorst; abs(elbowM - elbowA); abs(endM - endA)]);
end
fprintf('largest difference from the closed form: %.3g\n', armWorst);

figure('Name', 'Two-link arm');
hold on;
for k = 1:size(armAngles, 1)
    [elbowM, endM] = forwardKinematics(pga, L1, L2, armAngles(k, 1), armAngles(k, 2));
    plot([0, elbowM(1), endM(1)], [0, elbowM(2), endM(2)], '-o', 'LineWidth', 3, ...
        'DisplayName', sprintf('th1=%g, th2=%g', armAngles(k, 1), armAngles(k, 2)));
end
axis equal; grid on; xlim([-2.0, 2.2]); ylim([-2.0, 2.2]);
title('Two-link arm: forward kinematics by motor composition');
legend('FontSize', 8, 'Location', 'northeast');
hold off;

%% 43. CGA points, circles and spheres
% CGA embeds Euclidean $n$-space into the Minkowski space $\mathbf{R}^{n+1,1}$
% with basis $(e_1, \dots, e_n, e_+, e_-)$. The *null basis*
%
% $$e_o = \frac{1}{2}(e_- - e_+), \qquad e_\infty = e_+ + e_-, \qquad e_o^2 = e_\infty^2 = 0, \quad e_o \cdot e_\infty = -1$$
%
% turns a Euclidean point $p$ into the *null vector*
%
% $$P = p + e_o + \frac{1}{2}\|p\|^2 e_\infty, \qquad P \cdot P = 0, \qquad P \cdot Q = -\frac{1}{2}\|p - q\|^2 :$$
%
% the Euclidean distance is inside the algebra. Geometric objects are
% blades; transformations are similitudes (versors) of the Minkowski space,
% so everything from Parts II-V applies unchanged: |gaOp| builds objects,
% |mapSubspace| applies versors, |*| composes them.
%
% An *OPNS* (outer product null space) blade of $k + 1$ points,
% $P_0 \wedge \cdots \wedge P_k$, is the circle through three points or the
% sphere through four. The dual *IPNS* encoding is the metric-orthogonal
% complement: a grade-1 *dual hypersphere*
%
% $$\sigma = c + e_o + \frac{1}{2}(\|c\|^2 - \rho^2)\, e_\infty, \qquad \sigma \cdot P = 0 \iff \|p - c\|^2 = \rho^2 .$$
%
% Decoding runs the contractions $e_\infty \rfloor X$ and $e_o \rfloor X$.
% |decodeOpnsBlade| returns everything in one record
% (|nuga.geometry.CGaBladeComponents|): |Kind|, |Center|, |SquaredRadius|,
% the attitude, and the supporting simplex.
%
% |nuga.geometry.CanonicalCGaGeometricSpace.create(n)| uses the coordinates
% $(e_1, \dots, e_n, e_+, e_-)$; |nuga.geometry.WittCGaGeometricSpace.create(n)|
% uses the basis $(e_o, -e_\infty, e_1, \dots, e_n)$, in which a point $p$
% is written $(1;\ -\frac{1}{2}\|p\|^2;\ p)$: the same geometry in another
% layout (Section 48).
fprintf('--- conformal points ---\n');

cga = nuga.geometry.CanonicalCGaGeometricSpace.create(e3);
mk = cga.MinkowskiSpaceBase;

p1 = [1; 0; 0];
p2 = [0; 1; 0];
p3 = [-1; 0; 0];
P1 = cga.point(p1);
P2 = cga.point(p2);
P3 = cga.point(p3);

fprintf('P1 as a vector (e1..e3, e+, e-): %s\n', fmtv(P1.toVector()));
fprintf('P1 is null: %s\n', string(mk.isNullVector(P1.toVector())));
fprintf('P1 . P2   = %g   -1/2 ||p1-p2||^2 = %g\n', mk.innerProduct(P1.toVector(), P2.toVector()), ...
    -0.5 * sum((p1 - p2).^2));
fprintf('P1 . P1   = %g  (points are null)\n', mk.innerProduct(P1.toVector(), P1.toVector()));

%%
% Circles and spheres as blades.
fprintf('--- circles and spheres as blades ---\n');

circle = P1.gaOp(P2).gaOp(P3);                   % OPNS circle through three points
dc = cga.decodeOpnsRound(circle);
fprintf('circle: centre %s | squared radius %g | kind %s\n', fmtv(dc.Center, 6), round(dc.SquaredRadius, 6), ...
    string(dc.Kind));

% Sphere through the four unit-simplex corners: centre (1/2,1/2,1/2), squared radius 3/4.
P0s = cga.point([0; 0; 0]);
P1s = cga.point([1; 0; 0]);
P2s = cga.point([0; 1; 0]);
P3s = cga.point([0; 0; 1]);
sphereBlade = P0s.gaOp(P1s).gaOp(P2s).gaOp(P3s);
ds = cga.decodeOpnsHyperSphere(sphereBlade);
fprintf('sphere: centre %s | squared radius %g | kind %s\n', fmtv(ds.Center, 6), round(ds.SquaredRadius, 6), ...
    string(ds.Kind));

hs = cga.ipnsHyperSphere([1; 0; 0], 4.0);
dh = cga.decodeIpnsHyperSphere(hs);
fprintf('IPNS sphere centre %s | squared radius %g\n', fmtv(dh.Center, 6), dh.SquaredRadius);

% The full decode record and its helpers
comp = cga.decodeOpnsBlade(circle);
fprintf('decoded: kind = %s | centre = %s | rho^2 = %g | weight = %.6f\n', string(comp.Kind), ...
    fmtv(comp.Center), round(comp.SquaredRadius, 12), comp.getWeight());
simplexPoints = comp.getSupportingSimplexPoints();   % the points are the columns
disp('simplex points on the circle (columns):');
disp(round(simplexPoints, 4) + 0);

fprintf('point (0,-1,0) on circle: %s\n', string(cga.opnsRoundContainsPoint(circle, [0; -1; 0])));
fprintf('point (0,-2,0) on circle: %s\n', string(cga.opnsRoundContainsPoint(circle, [0; -2; 0])));

% a sphere as an OPNS blade: four points on the unit sphere
q4 = {[1; 0; 0], [0; 1; 0], [0; 0; 1], [-1; 0; 0]};
sph = cga.opnsRealRound(cga.EuclideanSpaceBase, q4{:});
sphCenterRadius = cga.decodeOpnsRoundCenterAndSquaredRadius(sph);   % struct: Center, SquaredRadius
fprintf('OPNS sphere through 4 points: centre %s  rho^2 %g\n', fmtv(sphCenterRadius.Center), ...
    round(sphCenterRadius.SquaredRadius, 9));

% a point pair and its endpoints
pp = cga.point([2; 0; 0]).gaOp(cga.point([4; 0; 0]));
[aEnd, bEnd] = cga.decodeOpnsBlade(pp).getPointPairEndpoints();
fprintf('point pair endpoints: %s %s\n', fmtv(aEnd), fmtv(bEnd));

%% 44. Classification and decoding
% Every CGA blade has a kind (|nuga.geometry.CGaBladeKind|): |DIRECTION|,
% |TANGENT|, |FLAT| or |ROUND|. The kind describes the Euclidean meaning of a
% blade. With $E$ a Euclidean attitude blade, the encodings are
% (Dorst-Fontijne-Mann, Table 14.1):
%
% $$\mathrm{direction}: E \wedge e_\infty, \quad \mathrm{flat}: C \wedge E \wedge e_\infty, \quad \mathrm{tangent}: C \wedge T_c[E], \quad \mathrm{round}: S \wedge T_c[E],$$
%
% where $T_c[a] = a + (c \cdot a) e_\infty$ and $S$ is the sphere seed.
% Classification uses two contractions:
%
%  Kind (OPNS)  inf ^ X   inf _| X   X^2
%  -----------  --------  ---------  ------
%  direction    0         0          any
%  flat         0         nonzero    any
%  tangent      nonzero   nonzero    0
%  round        nonzero   nonzero    nonzero
%
% A point has grade 1 but is classed as |TANGENT| (a round of zero radius),
% so |isPointOrHyperSphere| is the test to use for points. |gaDual| gives the
% dual blade, and OPNS/IPNS duality is the metric dual of the conformal
% space.
fprintf('--- flats, tangents, directions, duality, classification ---\n');

euc3 = cga.EuclideanSpaceBase;
xAxisBlade = cga.opnsFlat([0; 0; 0], euc3.subspace([1; 0; 0]));
fprintf('x-axis kind: %s | contains (5,0,0): %s | dist of (0,2,0): %g\n', ...
    string(cga.getOpnsBladeKind(xAxisBlade)), string(cga.opnsFlatContainsPoint(xAxisBlade, [5; 0; 0])), ...
    round(cga.opnsFlatDistanceToPoint(xAxisBlade, [0; 2; 0]), 6));

planeDual = cga.ipnsHyperPlane([0; 0; 1], 2.0);      % z = 2
fprintf('dual plane contains (1,1,2): %s\n', string(cga.ipnsFlatContainsPoint(planeDual, [1; 1; 2])));

tangentBlade = cga.opnsTangent([1; 0; 0], euc3.subspace([0; 1; 0]));
directionBlade = cga.opnsDirection(euc3.subspace([0; 0; 1]));
fprintf('tangent kind: %s | direction kind: %s\n', string(cga.getOpnsBladeKind(tangentBlade)), ...
    string(cga.getOpnsBladeKind(directionBlade)));

% OPNS <-> IPNS duality is the metric dual of the conformal space
dualCircle = circle.gaDual();
fprintf('dual of the circle is IPNS: %s\n', string(cga.getIpnsBladeKind(dualCircle)));
dualCircleDecoded = cga.decodeIpnsRoundCenterAndSquaredRadius(dualCircle);
fprintf('same centre / radius: %s %g\n', fmtv(dualCircleDecoded.Center), round(dualCircleDecoded.SquaredRadius, 12));

exampleNames = {'CGA point', 'IPNS hyper-plane', 'IPNS hyper-sphere', 'OPNS circle', 'OPNS sphere'};
exampleBlades = {cga.point([1; 2; 3]), cga.ipnsHyperPlane([0; 0; 1], 2.0), hs, circle, sphereBlade};
exampleKinds = strings(1, numel(exampleBlades));
examplePointOrSphere = false(1, numel(exampleBlades));
fprintf('\n%-20s %-12s %s\n', 'object', 'kind', 'point or sphere?');
for k = 1:numel(exampleBlades)
    exampleKinds(k) = string(cga.getBladeKind(exampleBlades{k}));
    examplePointOrSphere(k) = cga.isPointOrHyperSphere(exampleBlades{k});
    fprintf('%-20s %-12s %s\n', exampleNames{k}, exampleKinds(k), string(examplePointOrSphere(k)));
end

dualSphere = sphereBlade.gaDual();
dd = cga.decodeIpnsRound(dualSphere);
fprintf('dual of the OPNS sphere decodes to centre %s | squared radius %g\n', fmtv(dd.Center, 6), ...
    round(dd.SquaredRadius, 6));

%%
% The OPNS circle $P_1 \wedge P_2 \wedge P_3$: decoded centre and radius,
% containment tests, and the supporting simplex.
figure('Name', 'CGA circle');
hold on;
th = linspace(0, 2 * pi, 100);
rCircle = sqrt(dc.SquaredRadius);
plot3(dc.Center(1) + rCircle * cos(th), dc.Center(2) + rCircle * sin(th), dc.Center(3) + 0 * th, ...
    'Color', [0.12 0.47 0.71], 'LineWidth', 2);
testPoints = [p1, p2, p3, [0; -1; 0], [0; -2; 0]];
testNames = {'p_1', 'p_2', 'p_3', 'on circle', 'off circle'};
for k = 1:size(testPoints, 2)
    if cga.opnsRoundContainsPoint(circle, testPoints(:, k))
        color = [0.17 0.63 0.17];
    else
        color = [0.84 0.15 0.16];
    end
    scatter3(testPoints(1, k), testPoints(2, k), testPoints(3, k), 45, color, 'filled');
    text(testPoints(1, k), testPoints(2, k), testPoints(3, k), ['  ', testNames{k}], 'Color', color);
end
scatter3(dc.Center(1), dc.Center(2), dc.Center(3), 60, 'k', 'x');
scatter3(simplexPoints(1, :), simplexPoints(2, :), simplexPoints(3, :), 25, [0.58 0.40 0.74], 'filled');
xlabel('x'); ylabel('y'); zlabel('z');
xlim([-1.5, 1.5]); ylim([-1.5, 1.5]); zlim([-0.5, 0.5]);
view(-55, 25);
title('OPNS circle P_1 \wedge P_2 \wedge P_3: centre, radius and containment');
hold off;

%%
% The sphere through four points and the circle through three.
figure('Name', 'CGA sphere');
[ux, uy, uz] = sphere(30);
rSphere = sqrt(ds.SquaredRadius);
surf(ds.Center(1) + rSphere * ux, ds.Center(2) + rSphere * uy, ds.Center(3) + rSphere * uz, ...
    'FaceColor', [0.12 0.47 0.71], 'FaceAlpha', 0.25, 'EdgeColor', 'none');
hold on;
plot3(dc.Center(1) + rCircle * cos(th), dc.Center(2) + rCircle * sin(th), 0 * th, ...
    'Color', [0.84 0.15 0.16], 'LineWidth', 2.5);
corners4 = [0, 1, 0, 0; 0, 0, 1, 0; 0, 0, 0, 1];
scatter3(corners4(1, :), corners4(2, :), corners4(3, :), 40, 'k', 'filled');
axis equal; view(3);
title('Sphere through four points and the circle through three');
legend({'sphere', 'circle through P1, P2, P3', 'points'}, 'FontSize', 8, 'Location', 'northwest');
hold off;

%% 45. Versors: the conformal group
% Every conformal transformation is a product of *reflections in
% hyperspheres and hyperplanes* (a reflection in the dual sphere $\sigma$
% is the sphere inversion). The library builds each named versor from its
% reflections: translation by $a$ is the product of two parallel hyperplane
% reflections, and scaling by $s$ about $c$ the product of the reflections
% in two concentric spheres. The classic rotor forms
% $T = 1 - \frac{1}{2} a e_\infty$ and so on are exponentials of these same
% products.
%
%  Versor                               Factory
%  -----------------------------------  ----------------------------------------------------
%  translation                          translation(v), translationFromPoints(a, b)
%  rotation about a plane               euclideanRotationFromPlaneAngle(...)
%  rotation about an axis               euclideanRotation3d(axis, angle),
%                                       euclideanRotationAroundAxis3d(p, axis, angle)
%  uniform scaling                      scaling(center, s), dilation(s, c)
%  sphere inversion                     sphericalInversion(c, rhoSq)
%  transversion                         transversion(v)
%  rigid motion                         scaledRigidBodyMotion, motorFromDualQuaternion3d
%  screw, loxodrome, circle reflection  pgaScrewMotion3d, loxodromicTransformation,
%                                       circleReflection
%
% The spherical inversion in the sphere of centre $c$ and squared radius
% $r^2$ sends $x$ to $c + r^2 (x - c) / |x - c|^2$. It maps lines to circles
% and circles to circles or lines.
fprintf('--- conformal versors act on the circle ---\n');

tV = cga.translation([0; 0; 5]);
movedCircle = tV.mapSubspace(circle);
fprintf('translated circle centre: %s\n', fmtv(cga.decodeOpnsRoundCenter(movedCircle)));

rotV = cga.euclideanRotation3d([0; 0; 1], pi / 2);
fprintf('rotated by 90 deg about z: %s\n', fmtv(cga.decodeOpnsRoundCenter(rotV.mapSubspace(circle))));

scV = cga.scaling(zeros(3, 1), 3.0);
scaledRadiusSq = cga.decodeOpnsRoundSquaredRadius(scV.mapSubspace(circle));
fprintf('scaled by 3: rho^2 -> %g\n', round(scaledRadiusSq, 9));

invV = cga.sphericalInversion(zeros(3, 1), 1.0);
pIn = invV.mapSubspace(cga.point([2; 0; 0]));
fprintf('inversion of the point (2,0,0): %s\n', fmtv(cga.decodeIpnsRoundCenter(pIn)));

composedV = tV * rotV;                      % rotation first, then translation
fprintf('composed versor centre: %s\n', fmtv(cga.decodeOpnsRoundCenter(composedV.mapSubspace(circle))));
fprintf('versor machinery: class = %s | reflections = %d | scale = %g | isometry = %s\n', class(rotV), ...
    rotV.Count, rotV.ScalingFactor, string(mk.isMetricIsometry(rotV.getIsometryMatrix())));

%%
% The inversion of a point in the unit sphere, and the inversion of a square
% grid in the plane (a 2D CGA is enough).
invPoint = cga.sphericalInversion(zeros(3, 1), 1.0).mapSubspace(cga.point([1; 2; 3]));
invPointCenter = cga.decodeIpnsTangent(invPoint).Center;
fprintf('inversion of (1,2,3) in the unit sphere: %s | expected (1,2,3)/14 = %s\n', ...
    fmtv(invPointCenter, 6), fmtv([1; 2; 3] / 14, 6));

cga2 = nuga.geometry.CanonicalCGaGeometricSpace.create(nuga.EuclideanQuadraticSpace.euclidean(2));
inv2 = cga2.sphericalInversion(zeros(2, 1), 1.0);
tLine = linspace(-2.5, 2.5, 120);
gridOffsets = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0];
figure('Name', 'Inversion of a grid');
for k = 1:numel(gridOffsets)
    for vertical = [true, false]
        if vertical
            linePts = [gridOffsets(k) * ones(size(tLine)); tLine];
        else
            linePts = [tLine; gridOffsets(k) * ones(size(tLine))];
        end
        subplot(1, 2, 1); hold on;
        plot(linePts(1, :), linePts(2, :), 'Color', [0 0.45 0.74]);
        imagePts = imagePoints(cga2, inv2, linePts(:, 1:4:end));
        subplot(1, 2, 2); hold on;
        plot(imagePts(1, :), imagePts(2, :), 'Color', [0.85 0.33 0.10]);
    end
end
subplot(1, 2, 1); axis equal; xlim([-2.8, 2.8]); ylim([-2.8, 2.8]); grid on; title('grid lines');
subplot(1, 2, 2); axis equal; xlim([-2.8, 2.8]); ylim([-2.8, 2.8]); grid on;
plot(cos(linspace(0, 2 * pi, 200)), sin(linspace(0, 2 * pi, 200)), 'k:');
title('after inversion in the unit circle');

%% 46. Moebius geometry: the inversion image of a line
% Inversion in the unit sphere maps a line *not* through the origin to a
% *circle through the origin*, and vice versa: the classic Moebius pairing,
% computed here with a single versor on an OPNS flat.
fprintf('--- the inversion image of a line ---\n');

e2c = cga2.EuclideanSpaceBase;
circ2 = cga2.opnsRealRound(e2c, [1; 0], [0; 1], [-1; 0]);
circ2Decoded = cga2.decodeOpnsRoundCenterAndSquaredRadius(circ2);
fprintf('circle through 3 points: centre %s  rho^2 %g\n', fmtv(circ2Decoded.Center), ...
    round(circ2Decoded.SquaredRadius, 12));

line2 = cga2.opnsFlat([2; 1], e2c.subspace([0; 1]));     % x = 2
lineImage = inv2.mapSubspace(line2);
lineImageDecoded = cga2.decodeOpnsRoundCenterAndSquaredRadius(lineImage);
fprintf('inverted line: kind %s  centre %s  rho^2 %g\n', string(cga2.getOpnsBladeKind(lineImage)), ...
    fmtv(lineImageDecoded.Center), round(lineImageDecoded.SquaredRadius, 12));
fprintf('image passes through the origin: %s  (|c|^2 == r^2: %g == %g)\n', ...
    string(cga2.opnsRoundContainsPoint(lineImage, zeros(2, 1))), ...
    round(sum(lineImageDecoded.Center.^2), 12), round(lineImageDecoded.SquaredRadius, 12));

% scaling and translation of the original circle
sc2 = cga2.scaling(zeros(2, 1), 3.0);
fprintf('circle rho^2 under scaling(3): %g\n', round(cga2.decodeOpnsRoundSquaredRadius(sc2.mapSubspace(circ2)), 9));
tr2 = cga2.translation([1; -2]);
translatedCircle = cga2.decodeOpnsRoundCenterAndSquaredRadius(tr2.mapSubspace(circ2));
fprintf('circle centre under translation (1,-2): %s  rho^2 %g\n', fmtv(translatedCircle.Center), ...
    round(translatedCircle.SquaredRadius, 12));

%%
% Sphere inversion in CGA: a line maps to a circle through the origin, and
% the unit circle is fixed.
circ2Image = cga2.decodeOpnsRoundCenterAndSquaredRadius(inv2.mapSubspace(circ2));
th = linspace(0, 2 * pi, 120);
figure('Name', 'Inversion of a line');
plot(cos(th), sin(th), 'Color', [0.5 0.5 0.5], 'DisplayName', 'unit circle (inversion sphere)');
hold on;
plot([2, 2], [-3, 3], 'Color', [0.12 0.47 0.71], 'LineWidth', 2, 'DisplayName', 'line x = 2 (OPNS flat)');
rImage = sqrt(lineImageDecoded.SquaredRadius);
plot(lineImageDecoded.Center(1) + rImage * cos(th), lineImageDecoded.Center(2) + rImage * sin(th), ...
    'Color', [0.84 0.15 0.16], 'LineWidth', 2, 'DisplayName', 'its image: circle through the origin');
plot(0, 0, '.', 'Color', [0.84 0.15 0.16], 'MarkerSize', 18, 'HandleVisibility', 'off');
plot(circ2Decoded.Center(1) + sqrt(circ2Decoded.SquaredRadius) * cos(th), ...
    circ2Decoded.Center(2) + sqrt(circ2Decoded.SquaredRadius) * sin(th), ...
    'Color', [0.17 0.63 0.17], 'LineWidth', 2, 'DisplayName', 'circle x^2 + y^2 = 1');
plot(circ2Image.Center(1) + sqrt(circ2Image.SquaredRadius) * cos(th), ...
    circ2Image.Center(2) + sqrt(circ2Image.SquaredRadius) * sin(th), '--', ...
    'Color', [0.17 0.63 0.17], 'LineWidth', 2, 'DisplayName', 'its image (itself)');
axis equal; xlim([-1.8, 2.8]); ylim([-1.8, 1.8]);
xlabel('x'); ylabel('y');
legend('FontSize', 9, 'Location', 'southeast');
title('Sphere inversion in CGA: a line maps to a circle through the origin');
hold off;

%% 47. Screw motions and interpolation of versors
% Because versors are similitudes, a *screw motion* (rotation about an axis
% plus translation along it) has a bivector logarithm; fractions of the
% logarithm give the intermediate motions, the Lie-group interpolation that
% moves a point along a helix.
fprintf('--- screw motion and its logarithm ---\n');

screwV = cga.pgaScrewMotion3d([0; 0; 0], [0; 0; 1], pi / 2, 1.0);   % 90 deg per 1 unit of climb
BLog = screwV.getLogarithmBivector();
P0c = cga.point([2; 0; 0]);

screwFractions = [0.25, 0.5, 1.0];
screwPoints = zeros(3, numel(screwFractions));
for k = 1:numel(screwFractions)
    St = mk.similitudeFromBivector(BLog * screwFractions(k));
    screwPoints(:, k) = cga.decodeIpnsRoundCenter(St.mapSubspace(P0c));
    fprintf('t = %4.2f: point at %s\n', screwFractions(k), fmtv(screwPoints(:, k), 6));
end

%%
% The helix swept by $\exp(t \log S)$ over four turns.
helixFractions = linspace(0, 4, 200);
helix = zeros(3, numel(helixFractions));
for k = 1:numel(helixFractions)
    helix(:, k) = cga.decodeIpnsRoundCenter(mk.similitudeFromBivector(BLog * helixFractions(k)).mapSubspace(P0c));
end
figure('Name', 'Screw motion');
plot3(helix(1, :), helix(2, :), helix(3, :), 'Color', [0.12 0.47 0.71], 'LineWidth', 2);
hold on;
plot3([0, 0], [0, 0], [0, 4], 'k--', 'LineWidth', 1.5);
scatter3(2, 0, 0, 40, [0.84 0.15 0.16], 'filled');
text(2.05, 0, 0, ' start');
xlabel('x'); ylabel('y'); zlabel('z');
legend({'helix', 'screw axis'}, 'FontSize', 9);
title('Helix: point P_0 swept by exp(t log S) of the screw versor S');
view(-60, 18);
hold off;

%% 48. Witt layout compared with the canonical layout
% |WittCGaGeometricSpace| builds the same conformal algebra in null
% coordinates: points are written as $(1;\ -\frac{1}{2}\|p\|^2;\ p)$ in the
% basis $(e_o, -e_\infty, e_1, \dots, e_n)$. Decoders, versors and
% predicates return the same Euclidean answers through the Hadamard change
% of basis, so either layout gives the same geometry.
fprintf('--- the Witt layout gives the same geometry ---\n');

wcga = nuga.geometry.WittCGaGeometricSpace.create(e3);
xPt = [1; 2; 3];
vTr = [0.5; -1; 2];

fprintf('point (1,2,3) in Witt coords (eo, -einf, e1, e2, e3): %s\n', fmtv(wcga.point(xPt).toVector()));

cOut = cga.decodeIpnsTangent(cga.translation(vTr).mapSubspace(cga.point(xPt))).Center;
wOut = wcga.decodeIpnsTangent(wcga.translation(vTr).mapSubspace(wcga.point(xPt))).Center;
fprintf('canonical translated point: %s\n', fmtv(cOut, 6));
fprintf('Witt translated point:      %s\n', fmtv(wOut, 6));
fprintf('layouts agree: %s\n', string(norm(cOut - wOut) < 1e-12));

wittCircle = wcga.point(p1).gaOp(wcga.point(p2)).gaOp(wcga.point(p3));
fprintf('same circle: kind %s | centre %s\n', string(wcga.getOpnsBladeKind(wittCircle)), ...
    fmtv(wcga.decodeOpnsRoundCenter(wittCircle)));

cSph = cga.decodeIpnsHyperSphere(cga.translation(vTr).mapSubspace(cga.ipnsHyperSphere(zeros(3, 1), 2.0)));
wSph = wcga.decodeIpnsHyperSphere(wcga.translation(vTr).mapSubspace(wcga.ipnsHyperSphere(zeros(3, 1), 2.0)));
fprintf('translated sphere, canonical: %s %g\n', fmtv(cSph.Center, 6), round(cSph.SquaredRadius, 6));
fprintf('translated sphere, Witt:      %s %g\n', fmtv(wSph.Center, 6), round(wSph.SquaredRadius, 6));

%% 49. Affine subspaces
% |nuga.geometry.AffineSubspace(origin, linearSubspace)| is the classical
% model: the flat $A = \{o + v : v \in L\}$ with $L$ a Euclidean subspace.
% Local coordinates are $z = Q^T (x - o)$; the projection is
% $o + Q Q^T (x - o)$; the distance to a point is $\|(I - Q Q^T)(x - o)\|$;
% the gap between two flats is measured on the join of the linear parts.
% |createFromPoints| is affine PCA: centroid first, then the leading
% singular directions of the centred data. A missing intersection is |[]|
% (Python |None|).
fprintf('--- affine subspaces ---\n');

lineAff = nuga.geometry.AffineSubspace.createFromPoints(e3, [0, 1, 2; 0, 0, 0; 1, 1, 1], 1);
fprintf('fitted line: origin %s  dimension %d\n', fmtv(lineAff.Origin), lineAff.SubspaceDimension);
qAf = [5; 3; 1];
fprintf('distance to (5,3,1): %g  projection: %s\n', round(lineAff.distanceTo(qAf), 12), fmtv(lineAff.project(qAf)));

lineZ = nuga.geometry.AffineSubspace([1; 0; 0], e3.subspace([0; 0; 1]));
intersectionAZ = lineAff.intersection(lineZ);
fprintf('intersection with z-axis line: %s\n', fmtv(intersectionAZ.Origin));

skewLine = nuga.geometry.AffineSubspace([0; 0; 2], e3.subspace([0; 1; 0]));
fprintf('skew line distance: %g  intersection empty: %s\n', round(lineAff.distanceTo(skewLine), 9), ...
    string(isempty(lineAff.intersection(skewLine))));
fprintf('parallel to x-shifted copy: %s\n', string(lineAff.isParallelTo( ...
    nuga.geometry.AffineSubspace([0; 5; 0], e3.subspace([1; 0; 0])))));

movedAff = lineAff.translate([0; 0; 4]);
fprintf('translated origin: %s\n', fmtv(movedAff.Origin));
clampedProjection = movedAff.projectClamped([9; 3; 0], -1, 2);
fprintf('clamped projection of (9,3,0) to local x in [-1, 2]: %s\n', fmtv(clampedProjection));

%%
% Skew lines, the segment that realises their gap, and the projection of a
% point.
figure('Name', 'Affine subspaces');
plot3([-0.5, 5.5], [0, 0], [1, 1], 'Color', [0.12 0.47 0.71], 'LineWidth', 2.5, 'DisplayName', 'line A = (t, 0, 1)');
hold on;
plot3([0, 0], [-0.8, 1.8], [2, 2], 'Color', [1 0.5 0.05], 'LineWidth', 2.5, 'DisplayName', 'skew line B = (0, s, 2)');
% the segment realising the gap (closest points computed by alternating projections)
pa = lineAff.project([0; 0; 2]);
pb = skewLine.project(pa);
pa = lineAff.project(pb);
plot3([pa(1), pb(1)], [pa(2), pb(2)], [pa(3), pb(3)], 'k-', 'LineWidth', 1.5, 'HandleVisibility', 'off');
midGap = (pa + pb) / 2;
text(midGap(1), midGap(2), midGap(3), sprintf('  gap = %.2f', lineAff.distanceTo(skewLine)));
scatter3(5, 3, 1, 40, [0.84 0.15 0.16], 'filled', 'HandleVisibility', 'off');
text(5, 3, 1, '  p = (5,3,1)');
pj = lineAff.project(qAf);
plot3([qAf(1), pj(1)], [qAf(2), pj(2)], [qAf(3), pj(3)], ':', 'Color', [0.84 0.15 0.16], ...
    'LineWidth', 1.5, 'HandleVisibility', 'off');
xlabel('x'); ylabel('y'); zlabel('z');
legend('FontSize', 9, 'Location', 'northwest');
title('Affine subspaces: skew lines, the gap segment, and projection of a point');
view(-60, 14);
hold off;

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end

function x = pgaXyz(pt)
%PGAXYZ Euclidean coordinates of a PGA point: solve n_j . x = -d_j over the planes of its basis.
B = pt.BasisMatrix;
x = B(1:3, :)' \ (-B(4, :)');
end

function [elbow, endPoint] = forwardKinematics(pga, L1, L2, th1, th2)
%FORWARDKINEMATICS Elbow and end point of the arm, from the motors R1 T1 R2 T2.
origin = zeros(3, 1);
zAxis = [0; 0; 1];
R1 = pga.euclideanRotationAroundAxis3d(origin, zAxis, th1);
T1 = pga.translation([L1; 0; 0]);
R2 = pga.euclideanRotationAroundAxis3d(origin, zAxis, th2);
T2 = pga.translation([L2; 0; 0]);
elbow = pgaXyz(R1.compose(T1).mapSubspace(pga.point(origin)));
endPoint = pgaXyz(R1.compose(T1).compose(R2).compose(T2).mapSubspace(pga.point(origin)));
end

function [elbow, endPoint] = analyticArm(L1, L2, th1, th2)
%ANALYTICARM Elbow and end point of the arm from the closed form.
elbow = [L1 * cos(th1); L1 * sin(th1); 0];
endPoint = elbow + [L2 * cos(th1 + th2); L2 * sin(th1 + th2); 0];
end

function out = imagePoints(cga2, inversion, pts)
%IMAGEPOINTS Images of the points (columns) under a CGA versor, decoded as IPNS tangents.
out = zeros(size(pts));
for k = 1:size(pts, 2)
    out(:, k) = cga2.decodeIpnsTangent(inversion.mapSubspace(cga2.point(pts(:, k)))).Center;
end
end
