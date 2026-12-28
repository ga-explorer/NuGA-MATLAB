classdef OutermorphismTest < CaseReplayTestCase
    %OUTERMORPHISMTEST Linear maps between spaces: the values that all ports share, identities in every kind of metric, decompositions,
    %   generators, cameras, and fits to simulated measurements.

    methods (Test)
        function sharedValues(tc)
            tc.replay('outermorphisms', @(c) tc.(['run_' c.name])(c));
        end

        function mapsBetweenSpaces(tc)
            tc.seed(1);
            E = @nuga.EuclideanQuadraticSpace.euclidean; C = @nuga.CanonicalQuadraticSpace.fromSignature;
            for x = tc.spaces()
                for y = {E(3), C(4, 1, 0), tc.indefinite()}
                    x1 = x{1}; y1 = y{1}; m = y1.Dimensions;
                    for A = {randn(m, 4), randn(m, 2) * randn(2, 4)}
                        A1 = A{1}; r = rank(A1);
                        f = nuga.outermorphisms.Outermorphism.fromMatrix(x1, A1, y1);
                        tc.verifyTrue(f.Rank == r && f.kernel().Grade == 4 - r && f.image().Grade == r, 'rank');
                        u = randn(4, 1); Q = randn(4, 2); v = x1.subspace(Q, 1.3);
                        % The image of an outer product is the outer product of the images.
                        if m > 2 && r > 2
                            tc.near(tc.multi(f * x1.subspace([u, Q])), tc.multi(y1.subspace(f * [u, Q])), 1e-9, 'outer product');
                        end
                        tc.near(tc.multi(f * v), f * tc.multi(v), 1e-9, 'blade');
                        b = x1.bivectorFromCoefficientsMatrix(tc.skew(4));
                        tc.near(tc.multi(f * b), f * tc.multi(b), 1e-10, 'bivector');
                        tc.near(f.compoundMatrix(2) * tc.minors(Q), tc.minors(A1 * Q), 1e-9, 'areas');
                        if ~x1.IsDegenerate   % f(X).Y = X.f'(Y)
                            w = y1.subspace(randn(m, 2));
                            tc.verifyTrue(abs(f.map(v).innerProduct(w) - v.innerProduct(f' * w)) < 1e-9, 'adjoint');
                        end
                        % All vectors of the pulled back plane land in the plane.
                        plane = y1.subspace(randn(m, m - 1)); P = plane.BasisMatrix;
                        Y = A1 * f.pullBack(plane).BasisMatrix;
                        tc.verifyTrue(norm(Y - P * (P.' * Y)) < 1e-9, 'pull back');
                    end
                end
            end
        end

        function operators(tc)
            tc.seed(2);
            M = @(f) f.Matrix; one = eye(4);
            F = nuga.outermorphisms.Outermorphism();     % for the static methods
            for x = tc.spaces()
                x1 = x{1};
                d = nuga.outermorphisms.OuterDerivation(x1, 0.3 * randn(4)); e = nuga.outermorphisms.OuterDerivation(x1, 0.3 * randn(4));
                f = d.exp(); g = e.exp();
                tc.near(M(f * f.inverse()), one, 1e-10, 'inverse');
                tc.near(M(f ^ 3), M(f * f * f), 1e-10, 'power');
                tc.near(M(f ^ -2), M(inverse(f * f)), 1e-10, 'negative power');
                tc.near(M(f.log()), M(d), 1e-10, 'logarithm');
                tc.near(M(f ^ 0.5 * f ^ 0.5), M(f), 1e-10, 'root');
                tc.near(M(f.interpolate(g, 0)), M(f), 1e-10, 'start');
                tc.near(M(f.interpolate(g, 1)), M(g), 1e-10, 'end');
                tc.near(f.determinant(), exp(d.trace()), 1e-10, 'determinant');
                tc.near(M(commutator(d + e, d - 2 * e)), M(-3 * d.commutator(e)), 1e-10, 'commutator');
                tc.near(f.characteristicCoefficients(), arrayfun(@(k) trace(f.compoundMatrix(k)), (0:4).'), 1e-10, 'traces');
                tc.near(M(f.adjugate() * f), f.determinant() * one, 1e-10, 'adjugate');
                singular = nuga.outermorphisms.Outermorphism.fromMatrix(x1, randn(4, 3) * randn(3, 4));
                tc.verifyTrue(singular.adjugate().Rank == 1, 'adjugate of a singular map');
                tc.near(tc.multi(f * x1.pseudoscalar(1)), f.determinant() * tc.multi(x1.pseudoscalar(1)), 1e-10, 'pseudoscalar');

                % The derivation is the rate of its flow.
                h = 1e-5; forward = d.exp(h); backward = d.exp(-h);
                blade = x1.subspace(randn(4, 2), 1.7); b = x1.bivectorFromCoefficientsMatrix(tc.skew(4));
                tc.near(eye(6) + d.compoundMatrix(2), eye(6) + (forward.compoundMatrix(2) - backward.compoundMatrix(2)) / (2 * h), 1e-8, 'flow');
                tc.near(d.mapMultivector(tc.multi(b)), tc.multi(d.mapBivector(b)), 1e-10, 'derivation of a bivector');
                rate = d.mapMultivector(tc.multi(blade));
                tc.near(rate, (forward * tc.multi(blade) - backward * tc.multi(blade)) / (2 * h), 1e-8, 'derivation of a blade');
                t = d.rateOf(blade);
                tc.near(rate, t.derivative().toMultivector(), 1e-10, 'rate of a blade');
                moved = f * t;
                tc.near(f * rate, moved.derivative().toMultivector(), 1e-9, 'image of a rate');
                tc.near(getfield(f * nuga.calculus.VectorTangent(x1, (1:4).', one), 'Rates'), M(f), 1e-10, 'rates of a vector'); %#ok<GFLD>
                turning = nuga.calculus.BivectorTangent(b, tc.skew(4));
                tc.near(getfield(f * turning, 'Rates'), M(f) * turning.Rates * M(f).', 1e-10, 'rates of a bivector'); %#ok<GFLD>

                n = randn(4, 1);
                reflection = F.hyperplaneReflection(x1, n); projection = F.hyperplaneProjection(x1, n);
                k = reflection.classify();
                tc.verifyTrue(k.Involution && k.SelfAdjoint && k.Isometry && k.Similitude && ~k.Rotation && ~k.Projection, 'reflection');
                tc.verifyTrue(projection.isOrthogonalProjection() && ~projection.IsInvertible, 'projection');
                if x1.IsDegenerate, continue; end

                tc.near(M(d.symmetricPart()) + d.skewBivector().GeneratorMatrix, M(d), 1e-10, 'parts');
                flow = nuga.outermorphisms.OuterDerivation.fromBivector(d.skewBivector());
                turn = flow.exp(); k = turn.classify();
                tc.verifyTrue(flow.generatesIsometries(), 'isometries');
                tc.verifyTrue(k.Automorphism && k.Rotation && k.Similitude && k.Normal && ~k.Scaling && ~k.SelfAdjoint && ~k.Zero, 'rotation');
                double_ = nuga.outermorphisms.Outermorphism.scaling(x1, 2) * turn;
                tc.near(double_.toSimilitude().getSimilarityMatrix(), 2 * M(turn), 1e-10, 'similitude');
                tc.near(tc.multi(turn.mapDualSubspace(blade)), tc.multi(turn * blade), 1e-10, 'dual blade');
                stretch = d.symmetricPart().exp();
                polar = polarDecomposition(turn * stretch);
                tc.near(M(polar.Isometry), M(turn), 1e-9, 'polar isometry');
                tc.near(M(polar.Stretch), M(stretch), 1e-9, 'polar stretch');

                embedding = nuga.outermorphisms.Outermorphism.subspaceEmbedding(blade);
                tc.verifyTrue(embedding.isIsometry(), 'embedding');
                tc.near(tc.multi(embedding * embedding.InputSpace.pseudoscalar(blade.magnitude())), tc.multi(blade), 1e-10, 'embedding');
                tc.near(M(f.restrict(blade)), M(f) * M(embedding), 1e-10, 'restriction');
                tc.near(turn.volumeFactor(blade), 1, 1e-10, 'area');
                tc.near(stretch.volumeFactor(), abs(stretch.determinant()), 1e-10, 'volume');
                p = nuga.outermorphisms.Outermorphism.subspaceProjection(blade); k = p.classify();
                tc.verifyTrue(k.Projection && k.OrthogonalProjection && k.SelfAdjoint && k.Normal && ~k.Injective, 'projection');
                tc.near(M(p) + M(nuga.outermorphisms.Outermorphism.subspaceRejection(blade)), one, 1e-10, 'rejection');
                % The entries are large for a plane that is nearly null, and so are the rounding errors of the square.
                R = M(nuga.outermorphisms.Outermorphism.subspaceReflection(blade));
                tc.verifyTrue(norm(R * R - one) <= 1e-12 * norm(R) ^ 2, 'reflection');
            end
        end

        function decompositions(tc)
            tc.seed(3);
            O = @nuga.outermorphisms.Outermorphism;
            for sizes = [4 4 6; 4 6 4]
                m = sizes(1); n = sizes(2); k = min(m, n);
                x = tc.definite(n); y = tc.definite(m);
                f = O(x, y, randn(m, n)); d = f.singularValueDecomposition();
                V = d.InputVectors; U = d.OutputVectors; s = d.SingularValues;
                tc.near(f.Matrix * V, U .* s.', 1e-10, 'stretches');
                tc.near(V.' * x.MetricMatrix * V, eye(k), 1e-10, 'input vectors');
                tc.near(U.' * y.MetricMatrix * U, eye(k), 1e-10, 'output vectors');
                condition = Inf; if m >= n, condition = s(1) / s(k); end
                tc.verifyTrue(f.norm() == s(1) && (f.conditionNumber() == condition), 'norm');
                tc.near(f.volumeFactor(d.inputSubspace(2)), d.largestGain(2), 1e-10, 'largest gain');
                tc.verifyTrue(isSameSpan(f * d.inputSubspace(2), d.outputSubspace(2)), 'output subspace');
                for i = 1:30, tc.verifyTrue(f.volumeFactor(x.subspace(randn(n, 2))) <= d.largestGain(2), 'largest gain'); end
                polar = f.polarDecomposition();
                tc.near(getfield(polar.Isometry * polar.Stretch, 'Matrix'), f.Matrix, 1e-10, 'polar'); %#ok<GFLD>
                tc.near(getfield(polar.outputStretch() * polar.Isometry, 'Matrix'), f.Matrix, 1e-10, 'left polar'); %#ok<GFLD>
                tc.verifyTrue(polar.Stretch.isSelfAdjoint() && polar.outputStretch().isSelfAdjoint() && polar.Isometry.isIsometry() == (m >= n), 'parts');
                for r = [2, k]
                    g = O(x, y, randn(m, r) * randn(r, n)); p = g.pseudoinverse();
                    tc.near(g.Matrix * p.Matrix * g.Matrix, g.Matrix, 1e-10, 'pseudoinverse');
                    tc.near(p.Matrix * g.Matrix * p.Matrix, p.Matrix, 1e-10, 'pseudoinverse');
                    tc.verifyTrue(isOrthogonalProjection(g * p) && isOrthogonalProjection(p * g), 'pseudoinverse');
                end
                low = f.lowRankApproximation(2);
                tc.verifyTrue(low.Rank == 2, 'low rank');
                tc.near(O(x, y, f.Matrix - low.Matrix).norm(), s(3), 1e-10, 'low rank');
                tc.checkError(@() f.lowRankApproximation(k + 1), 'rank');
            end
        end

        function specialCases(tc)
            tc.seed(4);
            O = @nuga.outermorphisms.Outermorphism.fromMatrix;
            e2 = nuga.EuclideanQuadraticSpace.euclidean(2); e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
            m2 = nuga.CanonicalQuadraticSpace.minkowski(2); m4 = nuga.CanonicalQuadraticSpace.minkowski(4);
            one = @nuga.outermorphisms.Outermorphism.identity;
            % The metric holds the weights of measurements.
            A = randn(6, 2); y = randn(6, 1); W = diag(0.1 + rand(6, 1));
            tc.near(O(e2, A, nuga.SylvesterQuadraticSpace.sylvester(W)).pseudoinverse() * y, (A.' * W * A) \ (A.' * W * y), 1e-10, 'weights');
            swap = O(m2, [0 1; 1 0]);
            tc.checkError(@() swap.polarDecomposition(), 'polar decomposition');
            tc.checkError(@() one(nuga.CanonicalQuadraticSpace.galilean(3)).polarDecomposition(), 'polar decomposition');
            tc.checkError(@() swap.singularValueDecomposition(), 'singular values');
            [Q, ~] = qr(randn(3));
            f = O(e3, 2 * Q, nuga.CanonicalQuadraticSpace.canonical([1; 1; 1]));
            tc.verifyTrue(f.isAutomorphism() && f.isSimilitude() && ~f.isIsometry() && f.toSimilitude().BaseSpace == e3, 'two classes');
            tc.near(f.toSimilitude().getSimilarityMatrix(), 2 * Q, 1e-10, 'two classes');
            change = nuga.outermorphisms.Outermorphism.changeOfCoordinates(m4, nuga.WittQuadraticSpace.witt(3, 1));
            tc.verifyTrue(change.isIsometry() && ~change.isAutomorphism() && ~change.isSimilitude(), 'coordinates');
            shear = O(e2, [1 1; 0 1]);
            tc.verifyTrue(isempty(shear.tryToSimilitude()), 'shear');
            tc.checkError(@() shear.toSimilitude(), 'shear');
            D = @(varargin) O(e3, diag([varargin{:}]));
            tc.near(D(-3, -3, 3).log().exp().Matrix, diag([-3 -3 3]), 1e-10, 'half turn');
            for g = {D(-1, -2, 1), D(-1, 1, 1), D(1, 1, 0)}, tc.checkError(@() g{1}.log(), 'logarithm'); end
            [s, l] = nuga.outermorphisms.Outermorphism.scaling(e3, -1e200).signAndLogDeterminant();
            tc.verifyTrue(s == -1 && abs(l - 3 * log(1e200)) < 1e-9, 'determinant');
            g = O(e2, randn(3, 2), e3);
            tc.verifyTrue(isequal(size(nuga.outermorphisms.Outermorphism.directSum({g, g}).Matrix), [6 4]), 'direct sum');
            z = nuga.CanonicalQuadraticSpace.canonical([1; -1; 1; -1]); p = one(m2);
            tc.verifyTrue(nuga.outermorphisms.Outermorphism.directSum({p, p}, z, z).isIdentity(), 'direct sum');
            tc.checkError(@() nuga.outermorphisms.Outermorphism.directSum({p, p}), 'direct sum');
            tc.checkError(@() O(e2, randn(2, 3), e3), 'size');
            tc.checkError(@() g.determinant(), 'determinant');
            tc.near(nuga.outermorphisms.Outermorphism.coordinateSelection(e3, [3 1], e2) * [1; 2; 3], [3; 1], 1e-15, 'selection');
            tc.near(nuga.outermorphisms.Outermorphism.coordinateEmbedding(e2, [3 1], e3) * [1; 2], [2; 0; 1], 1e-15, 'embedding');
            frame = randn(3, 5);
            tc.near(nuga.outermorphisms.Outermorphism.fromFrames(e3, frame, g.Matrix.' * frame, e2).Matrix, g.Matrix.', 1e-10, 'frames');
            % A map that is nearly singular by its scaling keeps small lengths.
            tc.near(D(1, 1e-7, 1e-9).volumeFactor(), 1e-16, 1e-10, 'small volume');
            % The same operator on multivectors
            h = O(m4, randn(4)); X = nuga.algebra.Multivector(m4, randn(16, 3));
            tc.near(h * X, h.toMultivectorOutermorphism() * X, 1e-10, 'multivectors');
            back = nuga.outermorphisms.OperatorOutermorphism.fromMultivectorOutermorphism(h.toMultivectorOutermorphism(), m4);
            tc.near(back.Matrix, h.Matrix, 1e-15, 'multivectors');
        end

        function projectiveMaps(tc)
            tc.seed(5);
            [K, R, t] = tc.exampleCamera();
            p3 = nuga.geometry.PGaGeometricSpace.create(3); p2 = nuga.geometry.PGaGeometricSpace.create(2);
            camera = tc.example('camera'); affine = tc.example('affine');
            a = randn(3, 1); b = randn(3, 1); h = K * (R * a + t);
            tc.near(camera.mapPoints(a), h(1:2) / h(3), 1e-10, 'image'); tc.near(camera.depths(a), h(3), 1e-10, 'depth');
            tc.verifyTrue(norm(R * camera.center() + t) < 1e-12, 'centre');
            tc.near(tc.multi(camera.mapFlat(p3.point(a))), tc.multi(p2.point(camera.mapPoints(a), h(3))), 1e-10, 'point');
            line = p3.line(a, b - a); image = p2.flat(camera.mapPoints(a), p2.EuclideanSpaceBase.subspace(camera.mapPoints(b) - camera.mapPoints(a)));
            tc.verifyTrue(camera.mapFlat(line).isSameSpan(image) && camera.mapDualFlat(line.hodgeDual()).isSameSpan(image.hodgeDual()), 'line');
            % The plane of an image line contains the line and the centre.
            plane = camera.pullBackFlat(camera.mapFlat(line)).BasisMatrix;
            on = @(s) abs(plane.' * [a, b, camera.center(); s, s, s]) < 1e-9;
            tc.verifyTrue(all(on(1) | on(-1)), 'plane of sight');
            k = camera.cameraParameters();
            tc.near([k.Calibration, k.Rotation, k.Translation], [K, R, t], 1e-10, 'parameters');
            tc.near(affine.linearPart().Matrix, affine.Matrix(1:3, 1:3), 1e-15, 'linear part');
            tc.verifyTrue(isempty(affine.tryToMotor()), 'no motor');
            tc.checkError(@() camera.linearPart(), 'linear part');
            motor = p3.translation(t).compose(p3.euclideanRotation(R)); f = p3.motorMap(motor);
            tc.near(f.mapPoints(a), R * a + t, 1e-10, 'motor');
            tc.near(f.tryToMotor().getSimilarityMatrix(), motor.getSimilarityMatrix(), 1e-10, 'motor');
            half = p3.affineMap().interpolate(f, 0.5);
            tc.verifyTrue(half.IsAffine, 'interpolation');
            tc.near(getfield(half * half, 'Matrix'), f.Matrix, 1e-10, 'interpolation'); %#ok<GFLD>
            tc.near(mapPoints(affine.inverse() * affine, a), a, 1e-10, 'inverse');
            tc.near(mapPoints(camera * f, a), camera.mapPoints(f.mapPoints(a)), 1e-10, 'composition');
        end

        function fits(tc)
            tc.seed(6);
            unit = @(f) f.Matrix / norm(f.Matrix, 'fro');
            for name = {'camera', 'homography', 'affine'}
                [f, range] = tc.example(name{1}); n = size(f.Matrix, 2) - 1;
                [x, y] = tc.simulate(name{1}, 12, 0, 0);
                r = tc.fitter(name{1}).fit(x, y);
                tc.verifyTrue(r.IsConverged, name{1});
                tc.near(unit(r.Map), unit(f), 1e-10, name{1});
                if ~f.IsAffine
                    a = range * randn(n, 12) / 2; b = range * randn(n, 12) / 2; ya = f.mapPoints(a); yb = f.mapPoints(b);
                    r = tc.fitter(name{1}).fit([], [], 'SourceLines', permute(cat(3, a, b), [1 3 2]), ...
                        'TargetLines', permute(cat(3, ya - 0.2 * (yb - ya), ya + 0.7 * (yb - ya)), [1 3 2]));
                    tc.near(unit(r.Map), unit(f), 1e-9, [name{1} ' from lines']);
                end
                % The covariance agrees with the errors: the mean square per number is 1. With a loss it is an approximation.
                for loss = {[], nuga.filtering.StudentTLoss()}
                    squares = 0; sigma = 0; runs = 40; point = repmat(0.3 * range, n, 1);
                    for i = 1:runs
                        [x, y] = tc.simulate(name{1}, 40, 0.01, 12 * ~isempty(loss{1}));
                        r = tc.fitter(name{1}, 'Loss', loss{1}, 'StartCount', 60).fit(x, y);
                        e = r.Map.mapPoints(point) - f.mapPoints(point);
                        squares = squares + e.' * (r.pointCovariance(point) \ e) / numel(e) / runs;
                        sigma = sigma + r.StandardDeviation / runs;
                        if ~isempty(loss{1}), tc.verifyTrue(min(r.Weights(1:12)) < 0.5, 'weights'); end
                    end
                    tc.verifyTrue(squares > 0.6 && squares < 1.7 && sigma > 0.0065 && sigma < 0.0135, ...
                        sprintf('%s: covariance %.2f, deviation %.4f', name{1}, squares, sigma));
                end
            end
        end

        function fitsOfLinearMaps(tc)
            tc.seed(7);
            [x, y] = tc.simulate('homography', 4, 0.1, 0);
            r = tc.fitter('homography').fit(x, y);
            tc.verifyTrue(r.Error < 1e-9 && isnan(r.StandardDeviation), 'four points');
            tc.checkError(@() tc.fitter('homography').fit(x(:, 1:3), y(:, 1:3)), 'three points');
            flat = [randn(2, 12); ones(1, 12)]; camera = tc.example('camera');
            tc.checkError(@() tc.fitter('camera').fit(flat, camera.mapPoints(flat)), 'points in a plane');
            x = randn(3, 9); y = randn(2, 3) * x + 0.01 * randn(2, 9);
            r = nuga.estimation.ProjectiveMapFit.fitOutermorphism(nuga.EuclideanQuadraticSpace.euclidean(3), x, y, nuga.EuclideanQuadraticSpace.euclidean(2));
            tc.near(r.Matrix, y / x, 1e-10, 'linear map');
            tc.near(r.Covariance, kron(eye(2), inv(x * x.')) * r.Error ^ 2 / 12, 1e-9, 'covariance');
        end

        function cameraMeasurements(tc)
            tc.seed(8);
            [K, R] = tc.exampleCamera();
            p = nuga.geometry.PGaGeometricSpace.create(3); s = nuga.filtering.MotorStates(p); m = nuga.filtering.MotorMeasurements(s);
            pose = s.moveBy(s.identity(), [0.3; -0.2; 0.25; 0.4; -0.1; 0.2]);
            motion = p.decodeMotion(pose); one = eye(6);
            camera = p.pinholeCamera(K, R, [0; 0; 7]);
            for frame = {'body', 'world'}
                if strcmp(frame{1}, 'body'), seen = @(x) motion.Rotation.' * (x - motion.Translation);
                else, seen = @(x) motion.Rotation * x + motion.Translation; end
                x = 3 * rand(3, 8) - 1.5; d = randn(3, 8); picture = @(x) camera.mapPoints(seen(x));
                starts = picture(x); ends = picture(x + d);
                for k = {m.cameraPoints(camera, x, starts + 5, 1, 'SeenFrom', frame{1}), ...
                        m.cameraLines(camera, x, d, starts + 5, ends + 3, 1, 'SeenFrom', frame{1})}
                    [~, J] = k{1}.linearize(s, pose); h = 1e-6; numeric = zeros(size(J));
                    for i = 1:6
                        numeric(:, i) = (k{1}.linearize(s, s.moveBy(pose, -h * one(:, i))) - k{1}.linearize(s, s.moveBy(pose, h * one(:, i)))) / (2 * h);
                    end
                    tc.near(J, numeric, 1e-7, 'derivatives');
                end
                % Exact image points have no residual, wherever they are on the line.
                exact = m.cameraLines(camera, x, d, picture(x + 0.3 * d), picture(x - 0.2 * d), 1, 'SeenFrom', frame{1});
                tc.verifyTrue(max(abs(exact.linearize(s, pose))) < 1e-8, 'exact lines');
                if strcmp(frame{1}, 'world'), continue; end
                for loss = {[], nuga.filtering.HuberLoss()}
                    points = starts + 0.5 * randn(2, 8);
                    if ~isempty(loss{1}), points(:, 1) = points(:, 1) + 150; end     % a wrong match
                    f = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(s, s.identity(), 0.5), 'Loss', loss{1});
                    f.update(m.cameraPoints(camera, x, points, 0.25));
                    f.update(m.cameraLines(camera, x, d, starts + 0.5 * randn(2, 8), ends + 0.5 * randn(2, 8), 0.25));
                    e = s.difference(pose, f.Mean);
                    tc.verifyTrue(max(abs(e)) < 0.05 && all(abs(e) <= 5 * sqrt(diag(f.Covariance.matrix()))), 'pose');
                end
            end
        end

        function equations(tc)
            tc.seed(10);
            O = nuga.outermorphisms.Outermorphism(); N = @nuga.outermorphisms.Outermorphism; e = nuga.EuclideanQuadraticSpace.euclidean(5);
            f = O.randomWithSingularValues(e, 1e-8 .^ linspace(0, 1, 5)); A = f.Matrix;
            tc.near(f.singularValueDecomposition().SingularValues, 1e-8 .^ linspace(0, 1, 5).', 1e-7, 'stretches');
            y = randn(5, 1); x = f \ y;
            % The residual is only a rounding error, although the condition number is 1e8.
            tc.verifyTrue(max(abs(A * x - y)) <= 100 * eps * max(abs(A) * abs(x)), 'residual');
            exact = randn(5, 1);
            tc.verifyTrue(norm(f.solve(A * exact) - exact) <= 1e-6 * norm(exact), 'solution');
            tc.near(f.solve([y, 2 * y]), [x, 2 * x], 1e-10, 'two columns');
            tc.near(inverse(f).solve(x), f * x, 1e-7, 'known inverse');
            flat = O.fromMatrix(e, randn(5, 2) * randn(2, 5));
            tc.checkError(@() flat \ y, 'singular'); tc.checkError(@() f.solve(ones(4, 1)), 'size');
            for sizes = [6 3 5; 3 6 5; 3 3 3]
                x1 = tc.definite(sizes(2)); y1 = tc.definite(sizes(1)); y = randn(sizes(1), 1);
                f = N(x1, y1, randn(sizes(1), sizes(3)) * randn(sizes(3), sizes(2)));
                tc.near(f.solveLeastSquares(y), f.pseudoinverse() * y, 1e-9, 'least squares');
            end
        end

        function gainsAndOrders(tc)
            tc.seed(11);
            O = nuga.outermorphisms.Outermorphism(); N = @nuga.outermorphisms.Outermorphism; x = tc.definite(4); y = tc.definite(6); one = eye(4);
            f = O.randomWithSingularValues(x, [5 3 2 0.5], y); d = f.singularValueDecomposition();
            tc.near(arrayfun(@(k) d.smallestGain(k), 0:4), [1 0.5 1 3 15], 1e-10, 'smallest gain');
            tc.near(arrayfun(@(k) f.conditionNumber(k), 0:4), [1 10 15 10 1], 1e-10, 'condition');
            for i = 1:30
                b = x.subspace(randn(4, 2));
                tc.verifyTrue(f.volumeFactor(b) >= d.smallestGain(2) * (1 - 1e-12), 'smallest gain');
            end
            g = f'; d = g.singularValueDecomposition();
            tc.verifyTrue(d.smallestGain() == 0 && g.conditionNumber(2) == Inf && g.distanceToIsometry() == Inf, 'kernel');
            g = O.randomWithSingularValues(x, [4 2 1 0.25]);
            tc.near([g.distanceToIsometry(), g.inverse().distanceToIsometry()], 3 * log(2) * [1 1], 1e-10, 'distance');
            tc.near(abs(g.volumePreservingPart().determinant()), 1, 1e-10, 'volume');
            shift = O.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(4), one(:, [2 3 4 1]));
            change = N(shift.Space, nuga.WittQuadraticSpace.witt(3, 1), randn(4));
            tc.verifyTrue(shift.getOrder() == 4 && isempty(shift.getOrder(3)) && isequal(shift.conjugateBy(change).getOrder(), 4), 'order');
            % The only eigenvalue of a shear is 1, but its order is infinite.
            tc.verifyTrue(~isFiniteOrder(O.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(2), [1 1; 0 1])), 'shear');
        end

        function means(tc)
            tc.seed(12);
            O = nuga.outermorphisms.Outermorphism(); w = [1 2 0.5 1.5]; M = @(f) f.Matrix;
            for x = tc.spaces()
                x1 = x{1};
                D = @(s) nuga.outermorphisms.OuterDerivation(x1, s * randn(4));
                draw = {@(s) D(s).exp()};
                if ~x1.IsDegenerate
                    draw{2} = @(s) O.scaling(x1, 1 + s) * exp(nuga.outermorphisms.OuterDerivation.fromBivector(D(s).skewBivector()));
                end
                for k = 1:numel(draw)
                    maps = arrayfun(@(i) draw{k}(0.1), 1:4, 'UniformOutput', false); change = draw{k}(0.3);
                    m = O.mean(maps, w); step = 0;
                    for i = 1:4, step = step + w(i) * M(log(m.inverse() * maps{i})); end
                    tc.verifyTrue(norm(step) < 1e-9, 'sum of the logarithms');
                    tc.verifyTrue(m.isSimilitude() == (k == 2), 'similitude');
                    tc.near(M(O.mean(maps([4 2 1 3]), w([4 2 1 3]))), M(m), 1e-9, 'order');
                    tc.near(M(O.mean(cellfun(@(f) change * f, maps, 'UniformOutput', false), w)), M(change * m), 1e-9, 'left');
                    tc.near(M(O.mean(cellfun(@(f) f * change, maps, 'UniformOutput', false), w)), M(m * change), 1e-9, 'right');
                    tc.near(M(O.mean(maps(1:2), [3 1])), M(maps{1}.interpolate(maps{2}, 0.25)), 1e-9, 'two maps');
                end
                one = O.identity(x1);
                tc.checkError(@() O.mean({one, O.fromMatrix(x1, diag([-1 1 1 1]))}), 'far apart');
                tc.checkError(@() O.mean({one}, [1 1]), 'weights');
            end
        end

        function boosts(tc)
            tc.seed(13);
            for p = [3 1; 1 3]
                s = nuga.CanonicalQuadraticSpace.fromSignature(p(1), p(2), 0); G = s.MetricMatrix;
                time = 4; if p(1) == 1, time = 1; end
                e = zeros(4, 1); e(time) = 1; sgn = G(time, time);
                d = nuga.outermorphisms.OuterDerivation(s, 0.4 * randn(4));
                f = exp(nuga.outermorphisms.OuterDerivation.fromBivector(d.skewBivector()));
                r = f.boostAndRotation(3 * e + 0.5 * rand(4, 1)); u = r.Observer; v = r.Velocity;
                tc.near(getfield(r.Boost * r.Rotation, 'Matrix'), f.Matrix, 1e-10, 'product'); %#ok<GFLD>
                tc.near(r.Rotation * u, u, 1e-10, 'rotation'); tc.near(r.Boost * u, f * u, 1e-10, 'boost');
                tc.near(getfield(exp(nuga.outermorphisms.OuterDerivation.fromBivector(r.Bivector)), 'Matrix'), r.Boost.Matrix, 1e-10, 'generator'); %#ok<GFLD>
                tc.near([sgn * u.' * G * (f * u), -sgn * (v.' * G * v)], [cosh(r.Rapidity), tanh(r.Rapidity) ^ 2], 1e-10, 'rapidity');
                one = nuga.outermorphisms.Outermorphism.identity(s);
                tc.verifyTrue(getfield(one.boostAndRotation(e), 'Rapidity') == 0, 'identity'); %#ok<GFLD>
                tc.checkError(@() f.boostAndRotation(circshift(e, 1)), 'spacelike');
                tc.checkError(@() boostAndRotation(nuga.outermorphisms.Outermorphism.scaling(s, -1), e), 'reversed time');
            end
        end

        function timeDependentFlows(tc)
            tc.seed(14);
            s = nuga.CanonicalQuadraticSpace.galilean(3); D = @() nuga.outermorphisms.OuterDerivation(s, randn(3));
            a = D(); b = D(); c = D(); flow = nuga.outermorphisms.OuterDerivation;
            rate = @(t) sin(2 * t) * a + cos(t) * b + t ^ 2 * c;
            exact = getfield(flow.magnusExp(rate, 0, 1, 512), 'Matrix'); %#ok<GFLD>
            e = arrayfun(@(n) norm(getfield(flow.magnusExp(rate, 0, 1, n), 'Matrix') - exact), [16 32 64]); %#ok<GFLD>
            tc.verifyTrue(all(e(1:2) > 12 * e(2:3)), sprintf('errors %.1e %.1e %.1e', e));
            for k = 1:2
                t = linspace(0, 1, 32 * k + 1);
                f = flow.magnusExpOfSamples(t, arrayfun(rate, t, 'UniformOutput', false)); e(k) = norm(f.Matrix - exact);
            end
            tc.verifyTrue(e(1) > 8 * e(2), sprintf('errors of samples %.1e %.1e', e(1:2)));
            tc.near(getfield(flow.magnusExp(@(t) a, 1, 3), 'Matrix'), getfield(a.exp(2), 'Matrix'), 1e-10, 'constant'); %#ok<GFLD>
            tc.checkError(@() flow.magnusExpOfSamples([0 0], {a, b}), 'times');
        end

        function coningCorrection(tc)
            tc.seed(15);
            s = nuga.filtering.ExtendedPoseStates(3); n = s.Dimension; g = [0; 0; -9.81];
            x = s.moveBy(s.encode(eye(3), [0; 0; 0], [0; 0; 0], [0; 0; 0]), 0.3 * randn(n, 1));
            u = [randn(3, 1); 5 * randn(3, 1)]; slopes = [8 * randn(3, 1); 20 * randn(3, 1)];
            step = @(x, u) s.inertialStep(x, u(1:3), u(4:6), 0.2, g, slopes);
            [y, F, B] = step(x, u); h = 1e-6; one = eye(n); J = zeros(n, n + 6);
            for i = 1:n + 6
                if i <= n, at = @(h) step(s.moveBy(x, h * one(:, i)), u);
                else, at = @(h) step(x, u + h * one(1:6, i - n)); end
                J(:, i) = (s.difference(y, at(h)) - s.difference(y, at(-h))) / (2 * h);
            end
            tc.near([F, B], J, 1e-7, 'derivatives');
            % With the slopes, the error of one step falls with the fifth power of the time, otherwise with the third one.
            w = @(t) [0.3; 1; -0.5] + t * [2; -1; 3]; a = @(t) [1; 2; 9] + t * [-4; 5; 1]; e = zeros(2);
            for k = 1:2
                T = 0.1 * k; exact = x;
                for i = 1:200, t = (i - 0.5) / 200 * T; exact = s.inertialStep(exact, w(t), a(t), T / 200, g); end
                e(1, k) = norm(s.difference(exact, s.inertialStep(x, w(T / 2), a(T / 2), T, g)));
                e(2, k) = norm(s.difference(exact, s.inertialStep(x, w(T / 2), a(T / 2), T, g, [2 -1 3 -4 5 1])));
            end
            tc.verifyTrue(all(e(2, :) < 0.05 * e(1, :)), sprintf('errors %.1e %.1e', e(:, 2)));
        end

        function subspaceCovariances(tc)
            tc.seed(16);
            x = tc.definite(4); y = tc.definite(3); A = randn(3, 4); source = randn(4, 30);
            blade = x.subspace(randn(4, 2), 1.3); image = nuga.outermorphisms.Outermorphism(x, y, A) * blade;
            states = nuga.filtering.SubspaceStates(x, 2); root = 0.004 * randn(4); squares = [0 0]; runs = 200;
            for i = 1:runs
                r = nuga.estimation.ProjectiveMapFit.fitOutermorphism(x, source, A * source + 0.01 * randn(3, 30), y, 'StandardDeviation', 0.01);
                seen = states.moveBy(blade, root * randn(4, 1));
                squares = squares + [distance(r.subspaceCovariance(blade), image), distance(r.subspaceCovariance(seen, root * root.'), image)] .^ 2 / 2 / runs;
            end
            % The mean of 200 squares with two degrees of freedom has the standard deviation 0.07.
            tc.verifyTrue(all(squares > 0.65 & squares < 1.4), sprintf('squares %.2f %.2f', squares));
            [p, q] = tc.simulate('camera', 20, 0.5, 0); camera = tc.example('camera'); lift = @(x) [x; 1 1];
            r = tc.fitter('camera').fit(p, q); E = @nuga.EuclideanQuadraticSpace.euclidean;
            line = r.subspaceCovariance(subspace(E(4), lift(p(:, 1:2))));
            d = line.distance(subspace(E(3), lift(camera.mapPoints(p(:, 1:2)))));
            tc.verifyTrue(d < 6, sprintf('image line %.2f', d));
            exact = nuga.estimation.ProjectiveMapFit.fitOutermorphism(E(2), eye(2), eye(2), E(2));
            tc.checkError(@() exact.subspaceCovariance(subspace(E(2), [1; 0])), 'no redundancy');
        end

        function reducedClarkeTransform(tc)
            tc.seed(9);
            for n = [3 5 6]
                c = nuga.symmetry.ClarkeTransform(n); f = c.getPlaneOutermorphism();
                u = randn(n, 1); i = randn(n, 1); m = 2 * c.PairCount;
                b = nuga.EuclideanQuadraticSpace.euclidean(n).bivectorFromOuterProduct(u, i);
                tc.verifyTrue(f.Rank == m, 'rank');
                tc.near(getfield(f * b, 'CoefficientsMatrix'), (f * u) * (f * i).' - (f * i) * (f * u).', 1e-10, 'voltage and current'); %#ok<GFLD>
                tc.near(c.getPlaneOutermorphism(1).Matrix, c.Matrix(2:3, :), 1e-15, 'one plane');
                tc.near(nuga.filtering.Covariance.of(2, n).map(f).matrix(), 2 * eye(m), 1e-10, 'covariance');
                tc.checkError(@() c.getPlaneOutermorphism([1 1]), 'pairs');
            end
        end
    end

    methods
        % ---------------------------------------------------- the shared values

        function all_(tc, c, r, tolerance)
            %ALL_ Compare the results in the struct r with the expected ones.
            for key = fieldnames(r).', tc.check(c, key{1}, r.(key{1}), tolerance); end
        end

        function run_map(tc, c)
            in = c.in; s = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0); e = nuga.EuclideanQuadraticSpace.euclidean(3);
            f = nuga.outermorphisms.Outermorphism.fromMatrix(s, in.a, e);
            r = struct('vector', f * in.x(:), 'blade', tc.plane(f * s.subspace(in.plane, 1.5)), ...
                'bivector', getfield(f * s.bivectorFromCoefficientsMatrix(in.c), 'CoefficientsMatrix'), 'adjoint', getfield(f', 'Matrix'), ...
                'compound', f.compoundMatrix(2), 'kernel', tc.projector(f.kernel()), 'pull_back', tc.projector(f.pullBack(e.subspace(in.target)))); %#ok<GFLD>
            tc.all_(c, r, 1e-10);
        end

        function run_operator(tc, c)
            in = c.in; s = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0); x = in.x(:); F = nuga.outermorphisms.Outermorphism();
            f = F.fromMatrix(s, in.a); blade = s.subspace(in.plane);
            turn = s.similitudeFromBivector(s.bivectorFromCoefficientsMatrix(in.c), 2);
            r = struct('determinant', f.determinant(), 'inverse', f.inverse().Matrix, 'power', f.power(3).Matrix, 'normal', f.mapHyperplaneNormal(x), ...
                'dual_blade', tc.plane(f.mapDualSubspace(blade)), 'hyperplane_reflection', F.hyperplaneReflection(s, x).Matrix, ...
                'projection', F.subspaceProjection(blade).Matrix, 'rejection', F.subspaceRejection(blade).Matrix, ...
                'reflection', F.subspaceReflection(blade).Matrix, 'similitude', F.fromSimilitude(turn).Matrix, ...
                'coordinates', F.changeOfCoordinates(s, nuga.WittQuadraticSpace.witt(3, 1)).Matrix);
            tc.all_(c, r, 1e-10);
        end

        function run_projective(tc, c)
            in = c.in; x = in.x(:); p = nuga.geometry.PGaGeometricSpace.create(3);
            camera = p.pinholeCamera(in.calibration, [], in.translation(:));
            % The image line n.x + d = 0 as the vector n + d e0
            line = camera.mapFlat(p.line(x, in.d(:))).BasisMatrix;
            line = line * sign(line(1)) / norm(line(1:2));
            r = struct('homography', p.homography(in.h).mapPoints(x), 'image', camera.mapPoints(x), 'depth', camera.depths(x), 'center', camera.center(), ...
                'line_normal', line(1:2), 'line_distance', line(3), 'clarke', nuga.symmetry.ClarkeTransform(6).getPlaneOutermorphism(1).Matrix);
            tc.all_(c, r, 1e-10);
        end

        function run_cameras(tc, c)
            in = c.in; p = nuga.geometry.PGaGeometricSpace.create(3); s = nuga.filtering.MotorStates(p); m = nuga.filtering.MotorMeasurements(s);
            camera = p.pinholeCamera(in.calibration, [], [0; 0; 7]);
            lines = m.cameraLines(camera, in.x.', in.d.', in.starts.', in.ends.', 0.36); points = m.cameraPoints(camera, in.x.', in.points.', 0.36);
            r = struct('points_residual', points.linearize(s, s.identity()), 'lines_residual', abs(lines.linearize(s, s.identity())));
            losses = struct('normal', {{[]}}, 'huber', nuga.filtering.HuberLoss(), 'student', nuga.filtering.StudentTLoss(3));
            for name = fieldnames(losses).'
                loss = losses.(name{1}); if iscell(loss), loss = []; end
                f = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(s, s.identity(), 0.1), 'Loss', loss);
                f.update(lines); f.update(points);
                motion = p.decodeMotion(f.Mean);
                r.([name{1} '_rotation']) = motion.Rotation; r.([name{1} '_translation']) = motion.Translation;
                r.([name{1} '_covariance']) = f.Covariance.matrix();
            end
            tc.all_(c, r, 1e-10);
        end

        function run_functions(tc, c)
            in = c.in; x = nuga.SylvesterQuadraticSpace.sylvester(in.metric_in); y = nuga.SylvesterQuadraticSpace.sylvester(in.metric_out);
            e = nuga.EuclideanQuadraticSpace.euclidean(4); F = nuga.outermorphisms.Outermorphism();
            f = F.fromMatrix(x, in.a, y); g = F.fromMatrix(e, in.square, x); h = F.fromMatrix(e, in.square);
            d = f.singularValueDecomposition(); polar = g.polarDecomposition(); blade = x.subspace(in.plane); restricted = f.restrict(blade).Matrix;
            turn = nuga.outermorphisms.OuterDerivation.fromBivector(h.skewBivector()).exp();
            [~, logDeterminant] = h.signAndLogDeterminant();
            maps = {f, h, turn, F.subspaceProjection(blade), F.hyperplaneReflection(e, in.a(1, :).'), F.scaling(e, -2)};
            kinds = cellfun(@(f) sum(2 .^ (0:17) .* cellfun(@double, struct2cell(f.classify())).'), maps);
            r = struct('singular_values', d.SingularValues, 'principal_plane', tc.projector(d.inputSubspace(2)), 'largest_gain', d.largestGain(2), ...
                'isometry', polar.Isometry.Matrix, 'stretch', polar.Stretch.Matrix, 'output_stretch', polar.outputStretch().Matrix, ...
                'pseudoinverse', f.pseudoinverse().Matrix, 'low_rank', f.lowRankApproximation(2).Matrix, 'condition_number', g.conditionNumber(), ...
                'volume_factor', f.volumeFactor(blade), 'restriction', restricted * restricted.', 'adjugate', h.adjugate().Matrix, ...
                'characteristic', h.characteristicCoefficients(), 'trace', h.trace(), 'symmetric', h.symmetricPart().Matrix, ...
                'nearest_similitude', h.nearestSimilitude().getSimilarityMatrix(), 'log_determinant', logDeterminant, 'kinds', kinds);
            tc.all_(c, r, 1e-10);
        end

        function run_generators(tc, c)
            in = c.in; s = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0); D = @(a) nuga.outermorphisms.OuterDerivation(s, a);
            d = D(in.a); e = D(in.b); f = d.exp(); polar = f.polarDecomposition();
            r = struct('exponential', f.Matrix, 'long_exponential', d.exp(9).Matrix, 'logarithm', f.log().Matrix, 'fractional_power', f.fractionalPower(0.3).Matrix, ...
                'interpolation', f.interpolate(e.exp(), 0.25).Matrix, 'commutator', d.commutator(e).Matrix, 'compound', d.compoundMatrix(2), ...
                'symmetric', d.symmetricPart().Matrix, 'skew', d.skewBivector().CoefficientsMatrix, ...
                'flow', nuga.outermorphisms.OuterDerivation.fromBivector(d.skewBivector()).exp().Matrix, ...
                'bivector', d.mapBivector(s.bivectorFromCoefficientsMatrix(in.c)).CoefficientsMatrix, 'isometry', polar.Isometry.Matrix, 'stretch', polar.Stretch.Matrix);
            tc.all_(c, r, 1e-10);
        end

        function run_fits(tc, c)
            in = c.in; p = nuga.geometry.PGaGeometricSpace.create(3); plane = nuga.geometry.PGaGeometricSpace.create(2);
            x = in.x.'; pairs = @(a, b) permute(cat(3, a, b), [2 3 1]);
            fit = @(varargin) nuga.estimation.ProjectiveMapFit(p, plane, varargin{:});
            fits = struct('camera', fit().fit(x, in.image.'), ...
                'lines', fit().fit(x, in.image.', 'SourceLines', pairs(in.starts, in.ends), 'TargetLines', pairs(in.first, in.last)), ...
                'huber', fit('Loss', nuga.filtering.HuberLoss()).fit(x, in.wrong.'), 'student', fit('Loss', nuga.filtering.StudentTLoss(3)).fit(x, in.wrong.'), ...
                'affine', nuga.estimation.ProjectiveMapFit(p, p, 'IsAffine', true).fit(x, in.affine.'), ...
                'vectors', nuga.estimation.ProjectiveMapFit.fitOutermorphism(nuga.EuclideanQuadraticSpace.euclidean(3), x, in.affine.'));
            k = fits.camera.Map.cameraParameters();
            r = struct('camera_covariance', fits.camera.pointCovariance([0.3; 0.2; -0.1]), 'calibration', k.Calibration, 'rotation', k.Rotation, 'translation', k.Translation);
            for name = fieldnames(fits).'
                f = fits.(name{1}); A = f.Matrix;
                r.([name{1} '_matrix']) = A / (norm(A, 'fro') * sign(A(end, end))); r.([name{1} '_sigma']) = f.StandardDeviation;
                r.([name{1} '_weights']) = f.Weights; r.([name{1} '_residuals']) = f.Residuals.';
            end
            tc.all_(c, r, 1e-7);     % the iterations stop far below the noise, but above the rounding errors
        end

        function run_operations(tc, c)
            in = c.in; x = nuga.SylvesterQuadraticSpace.sylvester(in.metric_in); y = nuga.SylvesterQuadraticSpace.sylvester(in.metric_out);
            s = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0); O = nuga.outermorphisms.Outermorphism(); N = @nuga.outermorphisms.Outermorphism; one = eye(4);
            D = @(a) nuga.outermorphisms.OuterDerivation(s, a); flow = nuga.outermorphisms.OuterDerivation;
            f = N(x, y, in.a); g = O.fromMatrix(s, in.square); p = D(in.p); q = D(in.q); h = D(in.c); w = in.weights(:); t = in.times(:).';
            turn = @(d) exp(nuga.outermorphisms.OuterDerivation.fromBivector(d.skewBivector()));
            rate = @(t) p + sin(3 * t) * q + t ^ 2 * h;
            moving = boostAndRotation(turn(p), in.observer(:)); shift = O.fromMatrix(s, one(:, [4 1 2 3]));
            r = struct('solution', g \ in.y(1:4, :), 'least_squares', f.solveLeastSquares(in.y), ...
                'smallest_gain', f.singularValueDecomposition().smallestGain(2), 'condition', f.conditionNumber(2), 'distance', f.distanceToIsometry(), ...
                'volume_preserving', g.volumePreservingPart().Matrix, 'conjugate', p.exp().conjugateBy(g).Matrix, ...
                'order', shift.conjugateBy(g).getOrder(), 'mean', getfield(O.mean({p.exp(), q.exp(), h.exp()}, w), 'Matrix'), ...
                'mean_similitude', getfield(O.mean({turn(p), O.scaling(s, 2) * turn(q), turn(h)}, w), 'Matrix'), ...
                'boost', moving.Boost.Matrix, 'rotation', moving.Rotation.Matrix, 'rapidity', moving.Rapidity, 'velocity', moving.Velocity, ...
                'boost_bivector', moving.Bivector.CoefficientsMatrix, 'magnus', getfield(flow.magnusExp(rate, 0.2, 1.5, 3), 'Matrix'), ...
                'magnus_samples', getfield(flow.magnusExpOfSamples(t, arrayfun(rate, t, 'UniformOutput', false)), 'Matrix')); %#ok<GFLD>
            tc.all_(c, r, 1e-9);
        end

        function run_filter_coning(tc, c)
            in = c.in; s = nuga.filtering.ExtendedPoseStates(2);
            [R, T] = s.decode(s.changeVersor(in.change(:)));
            f = nuga.filtering.InertialFilter.create(R, T(:, 1), T(:, 2), diag(repelem([0.01 0.04 0.09], 3)), ...
                'Biases', 0.01 * ones(6, 1), 'BiasCovariance', 1e-3, 'ConingCorrection', true);
            for k = 1:4
                time = 0.1; if k == 2, time = 0.2; end
                f.predictInertial(in.w(k, :), in.a(k, :), time, 1e-3);
            end
            [R, T] = s.decode(f.Mean{1});
            tc.all_(c, struct('rotation', R, 'velocity', T(:, 1), 'position', T(:, 2), 'covariance', f.Covariance.matrix()), 1e-9);
        end

        function run_covariance(tc, c)
            in = c.in; x = nuga.SylvesterQuadraticSpace.sylvester(in.metric_in); y = nuga.SylvesterQuadraticSpace.sylvester(in.metric_out);
            fit = nuga.estimation.ProjectiveMapFit.fitOutermorphism(x, in.source.', in.target.', y); blade = x.subspace(in.plane);
            exact = fit.subspaceCovariance(blade); uncertain = fit.subspaceCovariance(blade, 1e-4); d = zeros(2, 3);
            for k = 1:3
                b = y.subspace(in.others(:, 2 * k - 1:2 * k));
                d(:, k) = [exact.distance(b); uncertain.distance(b)];
            end
            tc.all_(c, struct('image', tc.projector(exact.Mean), 'exact', d(1, :), 'uncertain', d(2, :)), 1e-8);
        end

        function run_integration_and_forms(tc, c)
            in = c.in; D = nuga.calculus.Operators; Domain = nuga.calculus.IntegrationDomain();
            ga = nuga.algebra.GeometricAlgebra.fromDiagonal([-1 1 1]); plane = nuga.algebra.GeometricAlgebra.fromDiagonal([-1 1]);
            space = nuga.algebra.GeometricAlgebra.euclidean(3); C = ga.multivector(in.c(:)); x = ga.vector(in.x); apex = ga.vector(in.corner);
            columns = ga.vectors(in.frame); field = @(p) p * C * p + C * sin(p.coefficient(1)); bend = @(varargin) tc.bend(apex, columns, varargin);
            patch = @(m, varargin) Domain.fromParametrization(bend, repmat([0 1], m, 1), varargin{:}); at = @(w) w.at(x).Components.toArray();
            r = struct('curl_curl', toArray(D.curl(@(p) D.curl(field, p), x)), ...
                'square', toArray(D.vectorDerivative(@(p) D.vectorDerivative(field, p), x)), ...
                'divergence_gradient', scalarPart(D.divergence(@(p) D.gradient(@(q) scalarPart(q * q) * cos(q.coefficient(2)), p), x)));
            for k = 0:3
                put = @(name) sprintf('%s_%d', name, k); w = nuga.forms.DifferentialForm(ga, k, @(p) grade(field(p), k));
                r.(put('hodge')) = at(w.hodgeDual()); r.(put('laplacian')) = at(w.laplacian()); r.(put('pull_back')) = 0;
                if k < 3
                    p = w.pullBack(@(q) bend(q.coefficient(1), q.coefficient(2)), plane);
                    r.(put('pull_back')) = [p.at(plane.vector(in.y)).Components.toArray(); zeros(4, 1)];
                    d = w.exteriorDerivative(); r.(put('derivative')) = at(d); r.(put('potential')) = at(d.potential(apex, 'Order', 8));
                    r.(put('boundary')) = w.integrate(boundary(patch(k + 1)), 'Order', 6);
                end
                if k > 0
                    flat = [{apex}, arrayfun(@(i) columns.column(i), 1:k, 'UniformOutput', false)];
                    r.(put('codifferential')) = at(w.codifferential()); r.(put('integral')) = w.integrate(patch(k), 'Order', 6);
                    r.(put('simplex')) = w.integrate(patch(k, 'Simplex', true), 'Order', 6);
                    r.(put('flat')) = w.integrate(Domain.simplex(flat), 'Order', 6);
                end
            end
            mesh = Domain.mesh(space, in.points.', [1 2 3; 1 3 4; 1 4 2; 2 5 3; 3 5 4; 4 5 2]); direction = in.density(:);
            shell = mesh.moments(); solid = moments(mesh.cone(space.vector(in.x)), [], 'Signed', true);
            weighted = mesh.moments(@(p) 1 + (direction.' * p.toVector(3)) ^ 2, 'Order', 4);
            r.shell_mass = shell.Mass; r.shell_centroid = shell.Centroid.toArray(); r.shell_second = shell.SecondMoment;
            r.solid_mass = solid.Mass; r.solid_centroid = solid.Centroid.toArray();
            r.solid_inertia = getfield(solid.inertia(nuga.EuclideanQuadraticSpace.euclidean(3), space.vector(direction)), 'Matrix'); %#ok<GFLD>
            r.weighted_mass = weighted.Mass; r.weighted_second = weighted.SecondMoment;
            r.measure = measure(patch(2), 'Order', 6); r.directed_measure = toArray(directedMeasure(patch(2), 'Order', 6));
            r.adaptive = getfield(integrateAdaptive(patch(1), @(p) sqrt(abs(p.coefficient(1) - in.corner(1)))), 'Value'); %#ok<GFLD>
            tc.all_(c, r, 1e-10);
        end

        function x = bend(~, apex, columns, u)
            %BEND A curved patch with the coordinates u.
            x = apex;
            for i = 1:numel(u), x = columns.column(i) * (u{i} + 0.3 * sin(u{i} * u{mod(i, numel(u)) + 1})) + x; end
        end

        function run_bilinear_form(tc, c)
            in = c.in; s = nuga.SylvesterQuadraticSpace.sylvester(in.metric); B = @(m) nuga.forms.BilinearForm(s, m);
            b = B(in.matrix); m = B(in.mass); x = in.x(:); u = s.subspace(in.u); p = b.symmetricPart();
            a = p.principalAxes(); modes = principalAxes(B(in.stiffness), m); d = B(in.a * diag([1 -2 0]) * in.a.');
            f = nuga.outermorphisms.Outermorphism.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(3), in.a, s);
            r = struct('value', b.evaluate(x, in.y), 'quadratic', b.quadratic(x), 'many', b.evaluate(in.u, in.v), ...
                'blades', b.evaluateBlades(u, s.subspace(in.v, 2)), 'compound', b.compoundMatrix(2), 'pull_back', b.pullBack(f).Matrix, ...
                'operator', b.toOperator().Matrix, 'bivector', b.toBivector().CoefficientsMatrix, ...
                'from_bivector', getfield(nuga.forms.BilinearForm.fromBivector(s.bivectorFromCoefficientsMatrix(in.c)), 'Matrix'), ...
                'signatures', [p.signature(), d.signature(), d.Rank], 'radical', tc.projector(d.radical()), ...
                'complement', tc.projector(b.orthogonalComplement(u)), 'principal_values', a.Values, 'principal_plane', tc.projector(a.subspace(2, 2)), ...
                'modes', modes.Values, 'softest_mode', tc.projector(modes.subspace(1)), 'nearest_positive', b.nearestPositive().Matrix, ...
                'limited', b.nearestPositive(0.3, m).Matrix); %#ok<GFLD>
            tc.all_(c, r, 1e-10);
        end

        % ------------------------------------------------------------- helpers

        function near(tc, a, b, tolerance, label)
            %NEAR The difference of two arrays or multivectors relative to their size.
            if isa(a, 'nuga.algebra.Multivector'), size0 = @(x) norm(x.enorm()); else, size0 = @(x) norm(x(:)); end
            e = size0(a - b) / max([size0(a), size0(b), 1e-300]);
            tc.verifyTrue(e <= tolerance, sprintf('%s: difference %.2e', label, e));
        end

        function f = fitter(tc, name, varargin)
            f = tc.example(name);
            f = nuga.estimation.ProjectiveMapFit(f.InputSpace, f.OutputSpace, 'IsAffine', f.IsAffine, varargin{:});
        end

        function [x, y] = simulate(tc, name, count, noise, wrong)
            %SIMULATE Points in a cube and their images with normal errors; the first ones have wrong images.
            [f, range] = tc.example(name);
            x = range * (2 * rand(size(f.Matrix, 2) - 1, count) - 1);
            y = f.mapPoints(x);
            y = y + noise * randn(size(y));
            y(:, 1:wrong) = y(:, 1:wrong) + 60 * noise * (2 * rand(size(y, 1), wrong) - 1);
        end
    end

    methods (Static)
        function X = multi(x)
            if isa(x, 'nuga.GrassmannSubspace'), X = nuga.algebra.Convert.fromSubspace(x); else, X = nuga.algebra.Convert.fromBivector(x); end
        end

        function P = projector(s), P = s.BasisMatrix * s.BasisMatrix.'; end
        function C = plane(s), q = s.BasisMatrix; C = s.Weight * (q(:, 1) * q(:, 2).' - q(:, 2) * q(:, 1).'); end
        function C = skew(n), C = randn(n); C = C - C.'; end

        function v = minors(Q)
            %MINORS The 2 x 2 minors, with the pairs of rows in the order of ascending bit masks.
            v = [];
            for j = 2:size(Q, 1), for i = 1:j - 1, v(end + 1, 1) = det(Q([i j], :)); end, end %#ok<AGROW>
        end

        function s = definite(n), A = randn(n); A = A.' * A + eye(n); s = nuga.SylvesterQuadraticSpace.sylvester(0.5 * (A + A.')); end

        function s = indefinite()
            [Q, ~] = qr(randn(4)); M = Q * diag([0.5 -1 1.5 2]) * Q.';
            s = nuga.SylvesterQuadraticSpace.sylvester(0.5 * (M + M.'));
        end

        function list = spaces()
            C = @nuga.CanonicalQuadraticSpace.fromSignature;
            list = {nuga.EuclideanQuadraticSpace.euclidean(4), C(2, 2, 0), nuga.CanonicalQuadraticSpace.galilean(4), nuga.WittQuadraticSpace.witt(3, 1), ...
                OutermorphismTest.indefinite()};
        end

        function [K, R, t] = exampleCamera()
            K = [800 3 320; 0 780 240; 0 0 1]; R = [cos(0.4) 0 sin(0.4); 0 1 0; -sin(0.4) 0 cos(0.4)]; t = [0.3; 0.1; 6];
        end

        function [f, range] = example(name)
            p = nuga.geometry.PGaGeometricSpace.create(3);
            switch name
                case 'camera'
                    [K, R, t] = OutermorphismTest.exampleCamera();
                    f = p.pinholeCamera(K, R, t); range = 1.5;
                case 'homography'
                    f = nuga.geometry.PGaGeometricSpace.create(2).homography([1.1 0.1 30; -0.05 0.9 10; 1e-3 -2e-3 1]); range = 100;
                otherwise
                    f = p.affineMap([1 0.2 0; 0.1 -1.5 0.3; 0 0.4 0.8], [1; 2; 3]); range = 2;
            end
        end
    end
end
