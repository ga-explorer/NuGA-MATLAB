classdef SymmetryTest < NewModulesTestCase
    %SYMMETRYTEST Symmetry groups, operator classes, transforms and passivity of nuga.symmetry.
    %   The first tests compare with NuGApy and NuGA.NET, the others check identities. NuGApy stores
    %   one sample in each row and MATLAB one in each column, so its signals are transposed here.

    methods (TestClassSetup)
        function load(tc)
            tc.loadReference();
        end
    end

    methods (Test)
        % ------------------------------------------------------------ reference values

        function groupsLikePython(tc)
            G = 'nuga.symmetry.Groups.';
            D = 'nuga.symmetry.Dihedral.';
            for c = tc.cases('symmetry_groups')
                n = c{1}.in.n; A = c{1}.in.a; r = c{1}.out; id = c{1}.id;
                named = struct('cyclic', feval([G 'cyclicPhaseShift'], n), ...
                    'cyclic_quarter', feval([G 'cyclicPhaseShiftWithQuarterTurn'], n), ...
                    'cyclic_conjugation', feval([G 'cyclicPhaseShiftWithQuarterTurnAndConjugation'], n), ...
                    'quarter', feval([G 'quarterTurn'], n), 'conjugation', feval([G 'phasorConjugation'], n), ...
                    'torus', feval([G 'topsTorus'], n), 'rotations', feval([G 'specialOrthogonal'], 2 * n), ...
                    'dihedral', feval([D 'phaseShift'], n), 'dihedral_quarter', feval([D 'phaseShiftWithQuarterTurn'], n), ...
                    'twisted', feval([G 'twistedTimeShift'], n, 1), ...
                    'lifted', feval([G 'channelAndTime'], feval([G 'cyclicChannelShift'], n), 2));
                for key = fieldnames(named).'
                    g = named.(key{1});
                    tc.verifyEqual(g.Name, r.(key{1}).name, id);
                    tc.close(g.average(A), r.(key{1}).average, 1e-13, [id ' ' key{1}]);
                    tc.close(nuga.symmetry.Operators.rho(A, g), r.(key{1}).rho, 1e-13, [id ' ' key{1}]);
                end
                d = c{1}.in.d;
                g = nuga.symmetry.DualPolarization.specialUnitary();
                tc.close(g.average(d), r.su2, 1e-14, 'su2');
                g = nuga.symmetry.DualPolarization.unitary();
                tc.close(g.average(d), r.u2, 1e-14, 'u2');
                tc.close(nuga.symmetry.DualPolarization.toQuaternion(d), r.quaternion, 1e-14, 'quaternion');
                s = nuga.symmetry.Operators.nestedResidual(A, named.cyclic, named.cyclic_quarter);
                tc.close([s.ToSmall, s.ToLarge, s.Between], r.nested, 1e-13, 'nested');
                blocks = nuga.symmetry.Dihedral.transferBlocks(named.dihedral.average(A), n, 2);
                tc.close(cat(3, blocks), permute(r.blocks, [2 3 1]), 1e-13, 'blocks');
                s = nuga.symmetry.Passivity.certify(A, named.cyclic);
                tc.close([s.Margin, s.Residual, s.FrobeniusResidual], r.certificate, 1e-13, 'certificate');
                tc.close(nuga.symmetry.Operators.rhoJ(A, nuga.symmetry.Groups.quarterTurnMatrix(n)), r.rho_j, 1e-14, 'rhoJ');
            end
        end

        function phasorsLikePython(tc)
            for c = tc.cases('symmetry_phasors')
                n = c{1}.in.n; z = tc.vec(c{1}.in.z); r = c{1}.out; id = c{1}.id;
                same = @(actual, name) tc.closeComplex(actual, tc.vec(r.(name)), 1e-13, [id ' ' name]);
                s = nuga.symmetry.SequenceTransform(n);
                same(s.analyze(z), 'sequences');
                t = nuga.symmetry.ClarkeTransform(n);
                same(t.analyze(z), 'clarke');
                t = nuga.symmetry.SparseSequenceRealization(n);
                same(t.analyze(z), 'sparse');
                for k = 1:n
                    tc.verifyEqual(nuga.symmetry.SequenceTransform.label(n, k - 1), r.labels{k}, id);
                end
                p = nuga.symmetry.Polarization.split(z);
                same(p.PlusPhasor, 'plus');
                same(p.MinusPhasor, 'minus');
                [major, minor] = nuga.symmetry.Polarization.semiAxes(z);
                tc.close([p.SemiMajor, p.SemiMinor], r.axes, 1e-13, id);
                tc.close([major, minor], r.semi_axes, 1e-13, id);
                tc.close(p.Energy, r.energy, 1e-13, id);
                tc.close(p.evaluate(0.7, 'plus'), r.point, 1e-13, id);
                t = nuga.symmetry.CirculantOperator(z);
                same(t.Eigenvalues, 'circulant');
                b = nuga.symmetry.BalancedStability(z);
                tc.close([b.Margin, b.spectralAbscissa(0.1 * diag(z))], [r.stability, r.abscissa], 1e-13, id);
            end
        end

        function signalsLikePython(tc)
            for c = tc.cases('symmetry_signals')
                x = c{1}.in.x.'; r = c{1}.out; id = c{1}.id;
                [n, T] = size(x);
                window = c{1}.in.window; t = c{1}.in.t;
                same = @(actual, name) tc.closeComplex(actual, tc.page(r.(name)), 1e-12, [id ' ' name]);
                real1 = @(actual, name) tc.close(actual, r.(name), 1e-12, [id ' ' name]);
                same(nuga.symmetry.Transforms.jointDft(x), 'joint');
                same(nuga.symmetry.Transforms.analyticMap(x).', 'analytic_map');
                tc.closeComplex(nuga.symmetry.Transforms.phasor(x, 1), tc.vec(r.phasor), 1e-13, id);
                z = nuga.symmetry.TimeFrequency.analyticSignal(x);
                same(z.', 'analytic');
                same(nuga.symmetry.TimeFrequency.instantaneousSymmetricalComponents(z).', 'components');
                real1(nuga.symmetry.Operators.hilbert(x).', 'hilbert');
                real1(nuga.symmetry.Operators.hilbertMatrix(T), 'hilbert_matrix');
                conv = nuga.symmetry.ConvolutionOperator.fromCirculantKernel(c{1}.in.kernel);
                real1(conv.apply(x).', 'convolution');
                same(conv.transferSurface(), 'surface');
                f = nuga.symmetry.RotatingFrameOperator(2, tc.vec(c{1}.in.ka).', tc.vec(c{1}.in.kb).');
                tc.closeComplex(f.apply(tc.vec(c{1}.in.z).'), tc.vec(reshape(r.frame, T, 2)).', 1e-12, id);
                real1(f.toRealMatrix(), 'frame_matrix');
                real1(f.minAugmentedHermitianEigenvalue(), 'frame_margin');
                real1(f.pairRho(3), 'pair_rho');
                h = nuga.symmetry.SteeredConvolution(fliplr(x));
                real1(h.apply(x).', 'steered');
                real1(h.linearPart(x).', 'linear_part');
                real1(h.nonlinearPart(x).', 'nonlinear_part');
                real1(permute(h.wienerKernel(), [3 1 2]), 'wiener');
                s = nuga.symmetry.PolarizedHarmonicSpectrum(x);
                real1(s.Sizes, 'sizes');
                real1(s.Harmonics, 'harmonics');
                real1(s.Energy, 'energy');
                s = nuga.symmetry.PolarizedHarmonicSpectrum(x, 'signal-adaptive');
                real1(s.Sizes, 'adaptive');
                H = nuga.symmetry.Passivity.symmetrizeSurface(conv.transferSurface() + 0.1i);
                real1(nuga.symmetry.Passivity.operatorFromSurface(H), 'surface_operator');
                d = nuga.symmetry.DftCartanStructure(T);
                same(d.fractionalPower(t), 'fractional');
                real1(d.Multiplicities, 'multiplicities');
                real1(d.Logarithm, 'logarithm');
                w = nuga.symmetry.ChannelUniformAnalysis.stft(window, 2, T);
                same(w.apply(x).', 'stft');
                [low, high] = nuga.symmetry.TimeFrequency.circularStftFrameBounds(window, 2, T);
                real1([low, high], 'bounds');
            end
        end

        function operatorsLikeNuGANet(tc)
            in = tc.R.net.symmetry.Inputs; out = tc.R.net.symmetry.Outputs;
            u = complex(in.u(1, :), in.u(2, :)).'; z = complex(in.z(1, :), in.z(2, :));
            x = in.samples.'; n = numel(u);
            two = @(v) [real(v(:)).'; imag(v(:)).'];
            tc.close(two(nuga.symmetry.SequenceTransform(n).analyze(u)), out.sequences, 1e-13, 'sequences');
            tc.close(two(nuga.symmetry.ClarkeTransform(n).analyze(u)), out.clarke, 1e-13, 'clarke');
            p = nuga.symmetry.Polarization.split(u);
            tc.close(two(p.PlusPhasor), out.plus, 1e-13, 'plus');
            tc.close(two(p.MinusPhasor), out.minus, 1e-13, 'minus');
            groups = {nuga.symmetry.Groups.cyclicPhaseShift(n), nuga.symmetry.Dihedral.phaseShift(n), ...
                nuga.symmetry.Dihedral.phaseShiftWithQuarterTurn(n), nuga.symmetry.Groups.topsTorus(n), ...
                nuga.symmetry.Groups.specialOrthogonal(2 * n)};
            names = {'cyclic', 'dihedral', 'dihedral_quarter_turn', 'torus', 'rotations'};
            for k = 1:5
                tc.close(nuga.symmetry.Operators.project(in.a, groups{k}), out.(names{k}), 1e-13, names{k});
            end
            groups = [groups(1:2), {nuga.symmetry.Groups.cyclicPhaseShiftWithQuarterTurn(n), nuga.symmetry.Groups.quarterTurn(n)}];
            tc.verifyEqual(cellfun(@(g) nuga.symmetry.Commutant.dimension(g), groups), reshape(out.dimensions, 1, []));
            X = nuga.symmetry.Transforms.jointDft(x);
            tc.close([real(X); imag(X)], out.joint_dft, 1e-13, 'joint');
            X = nuga.symmetry.TimeFrequency.analyticSignal(x).';
            tc.close([real(X); imag(X)], out.analytic, 1e-13, 'analytic');
            tc.close(nuga.symmetry.Operators.hilbert(x).', out.hilbert, 1e-13, 'hilbert');
            f = nuga.symmetry.RotatingFrameOperator.fromDqGains(numel(z), 2, 1.5, -0.5);
            tc.close(two(f.apply(z)), out.rotating_frame, 1e-13, 'rotating frame');
            h = nuga.symmetry.SteeredConvolution(in.kernel);
            tc.close(h.apply(in.x), out.steered, 1e-13, 'steered');
            h = nuga.symmetry.SteeredConvolution(in.kernel, @nuga.symmetry.Steering.leftMultiplication);
            tc.close(h.apply(in.x), out.steered_algebra, 1e-13, 'steered algebra');
        end

        % ---------------------------------------------------- groups and operator classes

        function commutantDimensions(tc)
            C = 'nuga.symmetry.Commutant.';
            G = 'nuga.symmetry.Groups.';
            D = 'nuga.symmetry.Dihedral.';
            for n = 3:6
                e = floor(n / 2) + 1;
                tc.dimension(feval([G 'cyclicChannelShift'], n), feval([C 'cyclicDecomposition'], n), n);
                tc.dimension(feval([G 'cyclicPhaseShift'], n), feval([C 'cyclicDecomposition'], n, 2), 4 * n);
                tc.dimension(feval([G 'quarterTurn'], n), feval([C 'quarterTurnDecomposition'], n), 2 * n ^ 2);
                tc.dimension(feval([G 'cyclicPhaseShiftWithQuarterTurn'], n), ...
                    feval([C 'cyclicWithQuarterTurnDecomposition'], n), 2 * n);
                tc.dimension(feval([G 'cyclicPhaseShiftWithQuarterTurnAndConjugation'], n), ...
                    feval([C 'cyclicWithQuarterTurnAndConjugationDecomposition'], n), n);
                g = feval([D 'group'], n);
                tc.verifyEqual(g.Order, 2 * n);
                tc.dimension(g, feval([D 'decomposition'], n), e);
                tc.dimension(feval([D 'phaseShift'], n), feval([D 'decomposition'], n, 2), 4 * e);
                tc.dimension(feval([D 'phaseShiftWithQuarterTurn'], n), feval([D 'circuitDecomposition'], n), 2 * e);
            end
            for n = 2:5
                g = feval([G 'specialOrthogonal'], n);
                tc.dimension(g, feval([C 'specialOrthogonalDecomposition'], n), 1 + (n == 2));
                tc.verifyEqual(feval([C 'classifyIrreducible'], g), 1 + (n == 2));
            end
            for n = 1:3
                tc.dimension(feval([G 'topsTorus'], n), feval([C 'torusDecomposition'], n), 2 * n);
            end
            for c = [3 3 4 3; 1 2 2 3]
                tc.dimension(feval([D 'onCircuits'], c(1), c(2)), feval([D 'circuitDecomposition'], c(1), c(2)), ...
                    2 * c(2) ^ 2 * (floor(c(1) / 2) + 1));
            end
            P = 'nuga.symmetry.DualPolarization.';
            tc.dimension(feval([P 'quaternionGroup']), feval([P 'decomposition']), 4);
            tc.dimension(feval([P 'specialUnitary'], 2), feval([P 'decomposition'], 2), 16);
            tc.verifyEqual(feval([C 'dimension'], feval([P 'unitary'])), 2);
            tc.verifyEqual(feval([C 'classifyIrreducible'], feval([P 'specialUnitary'])), 4);
            tc.verifyError(@() feval([C 'classifyIrreducible'], feval([G 'cyclicChannelShift'], 3)), 'nuga:ValueError');
        end

        function averageIsTheProjectionOnTheCommutant(tc)
            G = 'nuga.symmetry.Groups.';
            D = 'nuga.symmetry.Dihedral.';
            P = 'nuga.symmetry.DualPolarization.';
            cyclic = feval([G 'cyclicChannelShift'], 3);
            groups = {feval([G 'cyclicChannelShift'], 5), feval([G 'cyclicPhaseShift'], 4), feval([G 'phasorConjugation'], 3), ...
                feval([G 'quarterTurn'], 3), feval([G 'specialOrthogonal'], 2), feval([G 'specialOrthogonal'], 4), ...
                feval([G 'topsTorus'], 3), feval([G 'timeShift'], 4, 2), feval([G 'twistedTimeShift'], 6, 2), ...
                feval([G 'cyclicPhaseShiftWithQuarterTurn'], 3), feval([G 'channelAndTime'], cyclic, 4), ...
                feval([G 'channelAndTime'], feval([G 'specialOrthogonal'], 3), 3), feval([D 'phaseShift'], 4), ...
                feval([D 'onCircuits'], 3, 2), feval([D 'onCircuits'], 3, 3, true, true), ...
                feval([P 'specialUnitary'], 2), feval([P 'unitary'], 1)};
            rng = RandStream('mt19937ar', 'Seed', 1);
            for k = 1:numel(groups)
                g = groups{k};
                A = randn(rng, g.Dimension);
                B = nuga.symmetry.Commutant.basis(g);
                average = g.average(A);
                tc.close(average, nuga.symmetry.Commutant.projectOntoBasis(A, B), 1e-12, g.Name);
                tc.close(g.average(average), average, 1e-13, g.Name);
                % Pages are averaged at once
                pages = g.average(cat(3, A, average));
                tc.close(pages, cat(3, average, average), 1e-13, g.Name);
                class1 = nuga.symmetry.OperatorClass(g);
                tc.verifyTrue(class1.contains(average) && ~class1.contains(A), g.Name);
                tc.verifyEqual(class1.dimension(), size(B, 3), g.Name);
                tc.verifyTrue(class1.contains(class1.random(rng)), g.Name);
            end
            r = [cos(1), -sin(1); sin(1), cos(1)];          % generates an infinite group
            tc.verifyError(@() nuga.symmetry.FiniteMatrixGroup('irrational rotation', {r}, 50), 'nuga:ValueError');
        end

        function laddersAndNetworks(tc)
            z = nuga.symmetry.CirculantOperator.random(3, 25);
            s = nuga.symmetry.Ladder.classify(tc.realify(z.Matrix));
            tc.verifyLessThan(max([s(2:4).Rho]), 1e-14);
            tc.verifyGreaterThan(s(1).Rho, 0.01);
            tc.verifyEqual(numel(nuga.symmetry.Ladder.overview()), 12);
            tc.verifyError(@() nuga.symmetry.Ladder.classify(eye(3)), 'nuga:ValueError');
            z = nuga.symmetry.CirculantOperator.random(5, 1, true);
            s = nuga.symmetry.Ladder.classify(tc.realify(z.Matrix), nuga.symmetry.Ladder.dihedralRungs(5));
            tc.verifyLessThan(max([s.Rho]), 1e-14);
            s = nuga.symmetry.Ladder.circuitRungs(3, 2);
            tc.verifyEqual([s.ClassDimension], [8, 16, 24]);
            tc.verifyEqual(arrayfun(@(r) nuga.symmetry.Commutant.dimension(r.Group), s), [8, 16, 24]);
            % A double-circuit line has equal positive and negative sequence networks
            zs = [0.12 + 0.80i, 0.05 + 0.28i; 0.05 + 0.28i, 0.10 + 0.76i];
            zm = [0.05 + 0.33i, 0.05 + 0.27i; 0.05 + 0.27i, 0.05 + 0.31i];
            Z = nuga.symmetry.Operators.transposedLine(3, zs, zm);
            tc.verifyLessThan(nuga.symmetry.Operators.offSequenceCoupling(Z, 3), 1e-14);
            N = nuga.symmetry.Operators.sequenceNetworks(Z, 3);
            [zero, others] = nuga.symmetry.Operators.predictedNetworks(3, zs, zm);
            tc.closeComplex(N, cat(3, zero, others, others), 1e-14, 'networks');
            tc.closeComplex(N(:, :, 1), [0.22 + 1.46i, 0.15 + 0.82i; 0.15 + 0.82i, 0.20 + 1.38i], 1e-13, 'zero');
            tc.closeComplex(N(:, :, 2), [0.07 + 0.47i, 0.01i; 0.01i, 0.05 + 0.45i], 1e-13, 'positive');
            tc.closeComplex(nuga.symmetry.Operators.fromSequenceNetworks(N), Z, 1e-13, 'line');
            % Transfer blocks multiply like the operators
            rng = RandStream('mt19937ar', 'Seed', 3);
            for c = [3 4 5; 2 2 3]
                class1 = nuga.symmetry.OperatorClass(nuga.symmetry.Dihedral.onCopies(c(1), c(2)));
                A = class1.random(rng); B = class1.random(rng);
                a = nuga.symmetry.Dihedral.transferBlocks(A, c(1), c(2));
                b = nuga.symmetry.Dihedral.transferBlocks(B, c(1), c(2));
                ab = nuga.symmetry.Dihedral.transferBlocks(A * B, c(1), c(2));
                for k = 1:size(a, 3)
                    tc.close(ab(:, :, k), a(:, :, k) * b(:, :, k), 1e-12, 'blocks');
                end
                tc.close(nuga.symmetry.Dihedral.fromTransferBlocks(a, c(1)), A, 1e-13, 'blocks');
            end
        end

        function dualPolarization(tc)
            P = 'nuga.symmetry.DualPolarization.';
            E = feval([P 'quaternionBasis']);
            for k = 2:4
                tc.verifyEqual(E(:, :, k) * E(:, :, k), -eye(4));
            end
            tc.verifyEqual(E(:, :, 2) * E(:, :, 3) * E(:, :, 4), -eye(4));
            rng = RandStream('mt19937ar', 'Seed', 5);
            U = feval([P 'randomSu2'], rng);
            tc.closeComplex(U' * U, eye(2), 1e-14, 'unitary');
            tc.closeComplex(det(U), 1, 1e-14, 'det');
            M = feval([P 'onModes'], U);
            for k = 2:4
                tc.close(M * E(:, :, k), E(:, :, k) * M, 1e-14, 'commutes');
            end
            A = randn(rng, 4);
            g = feval([P 'specialUnitary']);
            tc.close(feval([P 'fromQuaternion'], feval([P 'toQuaternion'], A)), g.average(A), 1e-14, 'projection');
            shift = nuga.symmetry.Groups.timeShift(5, 2);
            passband = feval([P 'passbandGenerators'], 5);
            B = nuga.symmetry.Commutant.basisCommutingWith([reshape(passband, 1, []), reshape(shift.Generators, 1, [])]);
            tc.verifyEqual(size(B, 3), feval([P 'predictedTimeInvariantClassDimension'], 5));
        end

        % ----------------------------------------------------------------- transforms

        function sequencesAndCirculants(tc)
            s = nuga.symmetry.SequenceTransform(3);
            a = exp(2i * pi / 3);
            tc.closeComplex(s.fortescueAnalysisMatrix(), [1 1 1; 1 a a^2; 1 a^2 a] / 3, 1e-14, 'Fortescue');
            tc.verifyEqual(nuga.symmetry.SequenceTransform.label(3, 1), 'negative');
            tc.verifyEqual(nuga.symmetry.SequenceTransform.label(3, 1, 'acb'), 'positive');
            rng = RandStream('mt19937ar', 'Seed', 6);
            for n = [2, 3, 5, 8]
                z = nuga.symmetry.CirculantOperator.random(n, rng);
                u = complex(randn(rng, n, 1), randn(rng, n, 1));
                y = z.apply(u);
                S = nuga.symmetry.SequenceTransform(n);
                tc.closeComplex(z.Matrix * S.Matrix, S.Matrix * diag(z.Eigenvalues), 1e-13, 'eigenvectors');
                tc.closeComplex(z.applyViaSequences(u), y, 1e-13, 'sequences');
                tc.closeComplex(z.applyViaBalancedSets(u), y, 1e-13, 'sets');
                tc.closeComplex(z.draftRoute(u), z.Eigenvalues .* u, 1e-13, 'draft');
                z = nuga.symmetry.CirculantOperator.random(n, rng, true);
                tc.verifyTrue(z.isReciprocal() && z.reciprocityGap() < 1e-13);
                t = nuga.symmetry.SparseSequenceRealization(max(n, 3));
                tc.close(t.TransferMatrix.' * t.TransferMatrix, eye(2 * max(n, 3)), 1e-14, 'orthogonal');
                tc.verifyLessThanOrEqual(max(sum(t.TransferMatrix ~= 0, 2)), 2);
                p = t.planeTransfers();
                tc.close([p.Weight], ones(1, numel(p)) / sqrt(2), 1e-14, 'weights');
            end
            w = sqrt(2 / 3);
            c = nuga.symmetry.ClarkeTransform(3);
            tc.close(c.Matrix, [ones(1, 3) / sqrt(3); w * [1, -0.5, -0.5]; [0, 1, -1] / sqrt(2)], 1e-14, 'Clarke');
        end

        function dftRotor(tc)
            for n = 2:9
                c = nuga.symmetry.DftCartanStructure(n);
                F = c.Dft;
                tc.closeComplex(expm(1i * c.Logarithm), F, 1e-11, 'logarithm');
                tc.closeComplex(expm(1i * c.AlternativeLogarithm), F, 1e-11, 'alternative');
                for e = nuga.symmetry.DftCartanStructure.EIGENVALUES
                    P = c.projector(e);
                    tc.close(P * P, P, 1e-12, 'projector');
                    tc.closeComplex(F * P, e * P, 1e-12, 'eigenspace');
                end
                tc.close(sum(c.Projectors, 3), eye(n), 1e-12, 'sum');
                tc.verifyEqual(c.Multiplicities, nuga.symmetry.DftCartanStructure.predictedMultiplicities(n));
                tc.verifyEqual(c.SpinLiftPeriod, nuga.symmetry.DftCartanStructure.predictedSpinLiftPeriod(n));
                r = nuga.symmetry.RealifiedDftRotor(n);
                tc.close(expm(r.Generator), r.Matrix, 1e-11, 'generator');
                tc.verifyEqual(r.eigenvalueMultiplicities(), c.Multiplicities);
                blades = pi * c.eigenblade(-1) + pi / 2 * (c.eigenblade(1i) - c.eigenblade(-1i));
                tc.close(r.Generator, blades, 1e-12, 'blades');
                tc.close(r.fractionalPath(0.3) * r.fractionalPath(0.5), r.fractionalPath(0.8), 1e-12, 'path');
                tc.closeComplex(c.fractionalPower(0.3, true) * c.fractionalPower(0.7, true), F, 1e-12, 'power');
            end
            expected = [8, 10, 22, 28];
            periods = [4, 8, 8, 4];
            for n = 2:5
                c = nuga.symmetry.DftCartanStructure(n);
                r = nuga.symmetry.RealifiedDftRotor(n);
                B = nuga.symmetry.Commutant.basisCommutingWith({r.Matrix});
                tc.verifyEqual([size(B, 3), c.PredictedCommutantDimension], expected(n - 1) * [1, 1]);
                s = nuga.symmetry.SpinLift(c.Generator);
                tc.verifyLessThan(max(s.vectorActionError(), abs(s.ScalarPart)), 1e-10);
                tc.verifyEqual([s.period(), r.SpinLiftPeriod], periods(n - 1) * [1, 1]);
                closed = nuga.symmetry.SpinLift.closedProduct(c, s.Gammas);
                tc.verifyLessThan(min(norm(closed - s.Spinor), norm(closed + s.Spinor)), 1e-10);
            end
        end

        function convolutionsAndSignalModels(tc)
            rng = RandStream('mt19937ar', 'Seed', 31);
            h = nuga.symmetry.ConvolutionOperator.fromCirculantKernel(randn(rng, 3, 12));
            x = randn(rng, 3, 12);
            X = nuga.symmetry.Transforms.jointDft(x);
            tc.closeComplex(nuga.symmetry.Transforms.jointDft(h.apply(x)), h.transferSurface() .* X, 1e-12, 'theorem');
            tc.verifyLessThan(nuga.symmetry.Operators.realPairingDefect(X), 1e-13);
            tc.verifyLessThan(nuga.symmetry.Operators.parsevalDefect(x), 1e-11);
            tc.closeComplex(nuga.symmetry.Transforms.inverseJointDft(X), x, 1e-13, 'inverse');
            tc.close(h.toMatrix() * x(:), h.apply(x), 1e-12, 'matrix');
            groups = {nuga.symmetry.Groups.cyclicChannelShift(3), nuga.symmetry.Dihedral.group(4), nuga.symmetry.Groups.specialOrthogonal(3)};
            for k = 1:3
                g = groups{k};
                n = g.Dimension;
                h = nuga.symmetry.ConvolutionOperator.randomEquivariant(g, 6, rng);
                model = nuga.symmetry.SymmetrySignalModel(nuga.symmetry.Groups.channelAndTime(g, 6), 6, n);
                A = randn(rng, 6 * n);
                tc.verifyTrue(model.isFilter(h.toMatrix()) && ~model.isFilter(A) && model.isFilter(model.nearestFilter(A)), g.Name);
                tc.verifyGreaterThan(model.rho(A), 0.5);
                tc.verifyError(@() nuga.symmetry.SymmetrySignalModel(g, 6, n), 'nuga:ValueError');
            end
            for T = [23, 24]
                x = randn(rng, 3, T) * nuga.symmetry.Operators.zeroMeanProjector(T);
                Z = nuga.symmetry.Transforms.analyticMap(x);
                tc.verifyEqual(size(Z, 2), 11);
                tc.close(sqrt(T / 2) * norm(Z, 'fro'), norm(x, 'fro'), 1e-13, 'isometry');
                tc.close(nuga.symmetry.Transforms.inverseAnalyticMap(Z, T), x, 1e-13, 'inverse');
            end
        end

        function hilbertAndRotatingFrames(tc)
            rng = RandStream('mt19937ar', 'Seed', 41);
            for T = [15, 24]
                H = nuga.symmetry.Operators.hilbertMatrix(T);
                tc.close(H * H, -nuga.symmetry.Operators.zeroMeanProjector(T), 1e-14, 'square');
                angle = 2 * pi * 5 * (0:T - 1) / T + 0.3;
                tc.close(nuga.symmetry.Operators.hilbert(cos(angle)), sin(angle), 1e-13, 'cosine');
                H = nuga.symmetry.Operators.hilbertMatrix(T, 2);
                x = randn(rng, 2, T);
                tc.close(H * x(:), nuga.symmetry.Operators.hilbert(x), 1e-13, 'matrix');
                A = nuga.symmetry.ConvolutionOperator(randn(rng, 2, 2, T)).toMatrix();
                tc.close(A * H, H * A, 1e-12, 'time-invariant');
                tc.verifyLessThan(norm(nuga.symmetry.Operators.conjugatePartOnZeroMean(A, T, 2)), 1e-12 * norm(A));
            end
            f = nuga.symmetry.RotatingFrameOperator.fromDqGains(48, 6, 1.0, 0.6);
            M = f.toRealMatrix();
            tc.close(M * f.twistedShift(1), f.twistedShift(1) * M, 1e-13, 'twisted shift');
            tc.verifyEqual(f.mirrorBin(9), 3);
            tc.close(f.pairRho(9), 0.4 / sqrt(2.72), 1e-13, 'pair');
            % The definition, with a sum over all delays
            T = 10;
            [a, b, z] = deal(complex(randn(rng, 1, T), randn(rng, 1, T)), complex(randn(rng, 1, T), randn(rng, 1, T)), ...
                complex(randn(rng, 1, T), randn(rng, 1, T)));
            frame = exp(2i * pi * 3 * (0:T - 1) / T);
            y = zeros(1, T);
            for s = 0:T - 1
                w = z ./ frame;
                w = w(mod(s - (0:T - 1), T) + 1);
                y(s + 1) = frame(s + 1) * sum(a .* w + b .* conj(w));
            end
            f = nuga.symmetry.RotatingFrameOperator(3, a, b);
            tc.closeComplex(f.apply(z), y, 1e-12, 'definition');
            tc.close(f.minAugmentedHermitianEigenvalue(), nuga.symmetry.Passivity.margin(f.toRealMatrix()), 1e-11, 'passivity');
        end

        % ------------------------------------------------ polarization and time-frequency

        function polarization(tc)
            rng = RandStream('mt19937ar', 'Seed', 60);
            for n = [2, 3, 5]
                z = complex(randn(rng, n, 20), randn(rng, n, 20));
                p = nuga.symmetry.Polarization.split(z);
                tc.closeComplex(p.reconstruct(), z, 1e-13, 'sum');
                tc.close(p.Energy, sum(abs(z) .^ 2, 1), 1e-13, 'energy');
                tc.verifyFalse(any(p.IsLinear));
                tc.verifyTrue(all(nuga.symmetry.Polarization.isIsotropic([p.PlusPhasor, p.MinusPhasor])));
                tc.verifyLessThan(nuga.symmetry.Polarization.radiusSpread(p.PlusPhasor(:, 1)), 1e-13);
                axes1 = zeros(2, 20);
                for k = 1:20, axes1(:, k) = svd([real(z(:, k)), imag(z(:, k))]); end
                tc.close([p.SemiMajor; p.SemiMinor], axes1, 1e-13, 'axes');
                % The plus circle turns from p to -q, the minus circle from p to q
                turn = @(c) sum(p.evaluate(0, c) .* p.P) .* sum(p.evaluate(0.01, c) .* p.Q) ...
                    - sum(p.evaluate(0, c) .* p.Q) .* sum(p.evaluate(0.01, c) .* p.P);
                tc.verifyTrue(all(turn('plus') < 0) && all(turn('minus') > 0));
            end
            flat = [1; 2; 3] * (1 + 1i) + 1e-9i * [1; 0; 0];
            p = nuga.symmetry.Polarization.split([[1; -2; 0.5] * exp(0.7i), zeros(3, 1), flat]);
            tc.verifyEqual(p.IsLinear, [true, true, false]);
            tc.closeComplex(p.reconstruct(), [[1; -2; 0.5] * exp(0.7i), zeros(3, 1), flat], 1e-14, 'lines');
            tc.close(sum(p.P .* p.Q), zeros(1, 3), 1e-15, 'orthogonal');
            for n = 3:8
                k = 0:n - 1;
                fixed = nuga.symmetry.Operators.isSelfConjugateSequence(n, k);
                tc.verifyEqual(nuga.symmetry.Polarization.isIsotropic(nuga.symmetry.SequenceTransform(n).Matrix), ~fixed);
            end
            for c = [3 4 5; 24 24 9]
                x = randn(rng, c(1), c(2));
                for mode = {'symmetry-fixed', 'signal-adaptive'}
                    s = nuga.symmetry.PolarizedHarmonicSpectrum(x, mode{1});
                    tc.close(s.reconstruct(), x, 1e-13, mode{1});
                    tc.close(s.Energy, sum(x(:) .^ 2), 1e-13, mode{1});
                    circles = s.Phasors(:, s.IsCircle);
                    tc.verifyLessThan(max(abs(sum(circles .^ 2, 1))), 1e-13);
                end
            end
        end

        function timeFrequency(tc)
            rng = RandStream('mt19937ar', 'Seed', 11);
            x = randn(rng, 3, 512);
            window = nuga.symmetry.TimeFrequency.periodicHann(64);
            [low, high] = nuga.symmetry.TimeFrequency.circularStftFrameBounds(window, 16, 512);
            tc.close(low, high, 1e-13, 'tight');
            a = nuga.symmetry.ChannelUniformAnalysis.stft(window, 16, 512);
            w = a.apply(x);
            tiles = sum(abs(w) .^ 2, 1);
            tc.close(sum(tiles), low * sum(x(:) .^ 2), 1e-13, 'energy');
            P = nuga.symmetry.TimeFrequency.sequenceProjectors(3);
            tc.close(sum(nuga.symmetry.TimeFrequency.pieceEnergies(w, P), 1), tiles, 1e-12, 'pieces');
            b = nuga.symmetry.ChannelUniformAnalysis.analytic(512);
            c = nuga.symmetry.ChannelUniformAnalysis.stft(window, 32, 512, false);
            for k = 1:3
                defects = [a.commutationDefect(P(:, :, k), x), b.commutationDefect(P(:, :, k), x), c.commutationDefect(P(:, :, k), x)];
                tc.verifyLessThan(max(defects), 1e-12);
            end
            tc.verifyError(@() a.apply(x(:, 1:end - 1)), 'nuga:ValueError');
            % Two unresolved tones: an ellipse of constant size that precesses
            T = 4096;
            s = exp(2i * pi / 3 * [0; -1; 1]) / sqrt(3);
            t = 0:T - 1;
            x = real(s * exp(2i * pi * 400 * t / T) + 0.3 * conj(s) * exp(2i * pi * 420 * t / T));
            z = nuga.symmetry.TimeFrequency.analyticSignal(x);
            [~, minor] = nuga.symmetry.Polarization.semiAxes(z);
            tc.close(minor, 0.7 / sqrt(2) * ones(1, T), 1e-10, 'minor');
            C = nuga.symmetry.ClarkeTransform(3).Matrix;
            tc.close(nuga.symmetry.TimeFrequency.majorAxisTurns(z, C(2, :), C(3, :)), -10, 1e-6, 'turns');
        end

        % ------------------------------------------------ steered convolutions, passivity

        function steeredConvolutions(tc)
            rng = RandStream('mt19937ar', 'Seed', 3);
            h = randn(rng, 3, 32); x = randn(rng, 3, 32); w = randn(rng, 3, 32);
            f = nuga.symmetry.SteeredConvolution(h);
            y = f.apply(x);
            direct = zeros(3, 32);
            for s = 1:32
                len = norm(x(:, s));
                direct = direct + circshift(len * nuga.symmetry.Steering.minimalRotor(x(:, s) / len) * h, s - 1, 2);
            end
            tc.close(y, direct, 1e-13, 'definition');
            tc.close(f.linearPart(x) + f.nonlinearPart(x), y, 1e-13, 'parts');
            tc.close(f.apply(2.5 * x), 2.5 * y, 1e-13, 'homogeneous');
            tc.close(f.apply(circshift(x, 5, 2)), circshift(y, 5, 2), 1e-13, 'time-invariant');
            tc.verifyGreaterThan(norm(y + f.apply(w) - f.apply(x + w)) / norm(y), 0.05);
            % The periodic convolution is the wrapped convolution of nuga.signals
            full1 = nuga.signals.VectorSignals.vvConvolve([x, zeros(3, 32)], h);
            tc.close(y, full1(:, 1:32) + full1(:, 33:64), 1e-12, 'signals');
            % Steering fields
            u = [[-1; 0; 0; 0], [0.6; 0; 0.8; 0], [-1 + 5e-19; 1e-9; 0; 0], [1; 0; 0; 0]];
            F = nuga.symmetry.Steering.minimalRotor(u);
            for k = 1:4
                tc.close(F(:, :, k).' * F(:, :, k), eye(4), 1e-14, 'rotation');
                tc.close(det(F(:, :, k)), 1, 1e-14, 'rotation');
                tc.close(F(:, 1, k), u(:, k), 1e-14, 'image');
            end
            tc.verifyEqual(F(:, :, 4), eye(4));
            for n = [2, 4, 8]
                h = randn(rng, n, 16); a = randn(rng, n, 16); b = randn(rng, n, 16);
                f = nuga.symmetry.SteeredConvolution(h, @nuga.symmetry.Steering.leftMultiplication);
                tc.close(f.apply(a) + f.apply(b), f.apply(a + b), 1e-13, 'linear');
            end
            tc.verifyError(@() nuga.symmetry.Steering.leftMultiplication(ones(3, 1)), 'nuga:ValueError');
            f = nuga.symmetry.SteeredConvolution(randn(rng, 3, 8));
            x = randn(rng, 3, 8);
            tc.verifyLessThan(norm(f.haarAverage(x, 800, rng) - f.linearPart(x)) / norm(f.linearPart(x)), 0.2);
            S = nuga.symmetry.Steering.stabilizerFactor(@nuga.symmetry.Steering.minimalRotor, ...
                nuga.symmetry.Steering.randomRotation(3, rng), x(:, 1) / norm(x(:, 1)));
            tc.close(S(:, 1), [1; 0; 0], 1e-13, 'stabilizer');
            v = randn(rng, 3, 1);
            f = nuga.symmetry.SteeredConvolution(v);
            x = randn(rng, 3, 100000);
            y = nuga.signals.VectorSignals.scaleRotate(x, v);
            tc.close(y * x.' / size(x, 2), f.wienerKernel(), 0.04, 'Wiener');
        end

        function passivityAndStability(tc)
            rng = RandStream('mt19937ar', 'Seed', 21);
            Q = 'nuga.symmetry.Passivity.';
            g = nuga.symmetry.Groups.cyclicPhaseShiftWithQuarterTurn(3);
            for k = 1:30
                A = randn(rng, 6);
                P = g.average(A);
                tc.verifyGreaterThanOrEqual(feval([Q 'margin'], P), feval([Q 'margin'], A) - 1e-12);
                tc.verifyLessThanOrEqual(feval([Q 'gain'], P), feval([Q 'gain'], A) + 1e-12);
                s = feval([Q 'certify'], P + 0.05 * A + 4 * eye(6), g);
                tc.verifyTrue(s.Certified && feval([Q 'isPassive'], P + 0.05 * A + 4 * eye(6)));
            end
            H = feval([Q 'symmetrizeSurface'], complex(randn(rng, 3, 12), randn(rng, 3, 12)));
            H = H - feval([Q 'minRealPart'], H);
            tc.close(feval([Q 'margin'], feval([Q 'operatorFromSurface'], H)), 0, 1e-12, 'surface');
            c = nuga.symmetry.ConvolutionOperator.fromCirculantKernel(randn(rng, 3, 5));
            tc.close(feval([Q 'operatorFromSurface'], c.transferSurface()), c.toMatrix(), 1e-12, 'operator');
            tc.verifyError(@() feval([Q 'operatorFromSurface'], complex(randn(rng, 3, 4), 1)), 'nuga:ValueError');
            m = nuga.symmetry.MemorylessPassivity.fromDqGains(1.0, 0.6);
            tc.verifyTrue(m.IsPassive);
            tc.close(m.RhoJ, 0.4 / sqrt(2.72), 1e-14, 'share');
            for k = 1:200
                A = randn(rng, 2);
                m = nuga.symmetry.MemorylessPassivity(A);
                tc.verifyEqual(m.IsPassive, feval([Q 'isPassive'], A));
                tc.verifyTrue(~m.IsPassive || m.RhoJ <= m.PASSIVE_RHO_BOUND + 1e-12);
            end
            b = nuga.symmetry.BalancedStability([-1.4; 1.5; -0.2]);
            tc.close(sort(real(b.SequenceEigenvalues)), [-2.05; -2.05; -0.1], 1e-13, 'eigenvalues');
            tc.verifyTrue(b.IsStable);
            tc.close(b.Margin, 0.1, 1e-13, 'margin');
            for k = 1:100
                D = randn(rng, 3);
                D = D * (0.2 * rand(rng) / norm(D));
                tc.verifyTrue(~b.certifies(D) || b.spectralAbscissa(D) < 0);
            end
        end
    end

    methods
        function dimension(tc, group, decomposition, expected)
            %DIMENSION Compare the dimension of the commutant with its closed form.
            actual = [nuga.symmetry.Commutant.dimension(group), nuga.symmetry.Commutant.schurPrediction(decomposition)];
            tc.verifyEqual(actual, [expected, expected], group.Name);
        end

        function closeComplex(tc, actual, expected, tolerance, label)
            %CLOSECOMPLEX Compare real and imaginary parts.
            tc.close(cat(4, real(actual), imag(actual)), cat(4, real(expected), imag(expected)), tolerance, label);
        end

        function z = vec(~, a)
            %VEC Complex column of an M x 2 list of [re, im] pairs.
            z = complex(a(:, 1), a(:, 2));
        end

        function z = page(~, a)
            %PAGE Complex matrix of an M x N x 2 array.
            z = complex(a(:, :, 1), a(:, :, 2));
        end

        function A = realify(~, Z)
            %REALIFY Real form [Re, -Im; Im, Re] of a complex matrix.
            A = [real(Z), -imag(Z); imag(Z), real(Z)];
        end
    end
end
