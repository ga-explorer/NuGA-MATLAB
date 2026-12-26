classdef PolyphaseEstimate
    %POLYPHASEESTIMATE The components of a polyphase signal at one time, with their covariance, from a nuga.filtering.PolyphaseTracker.
    %     Time                     in seconds. The first sample has the time 0.
    %     Components               C x 3 matrix with the rows [sequence, harmonic, tone]
    %     Phases                   the number n of phases
    %     Mean, Covariance         the state: real(z) and imag(z) of each component, after the frequencies if these are unknown
    %     Phasors                  the complex phasor z of each component, as a peak value of one phase
    %     SynchronousPhasors       the phasors in frames that turn at the given or first frequency of each component since the first
    %                              sample. They are constant for a steady signal of this frequency.
    %     Amplitudes               and AmplitudeDeviations, to first order
    %     Frequencies              and FrequencyDeviations, zero for known ones
    %     Signal                   the values of all phases without the noise
    %     phasorCovariance(i)      the covariance of [real(z); imag(z)] for one component
    %     phasePhasors(h, tone)    the phasor of each phase at one frequency, with its covariance
    %
    %   The signal of the phase p = 0 ... n - 1 is the sum of real(z exp(2 pi i k p / n)) with the sequence k.
    %
    %   See also nuga.filtering.PolyphaseTracker, nuga.filtering.UncertainEllipse.

    properties (SetAccess = private)
        Time
        Components
        Phases
        Mean
        Covariance
    end

    properties (Dependent)
        Phasors
        SynchronousPhasors
        Amplitudes
        AmplitudeDeviations
        Frequencies
        FrequencyDeviations
        Signal
    end

    properties (Access = private)
        Nominal
        Unknown
    end

    methods
        function obj = PolyphaseEstimate(time, components, phases, mean, covariance, nominal, unknown)
            %POLYPHASEESTIMATE For nuga.filtering.PolyphaseTracker.
            if nargin == 0, return; end
            obj.Time = time; obj.Components = components; obj.Phases = phases; obj.Mean = mean; obj.Covariance = covariance;
            obj.Nominal = nominal; obj.Unknown = unknown;
        end

        function z = get.Phasors(obj)
            x = reshape(obj.Mean(obj.Unknown + 1:end), 2, []);
            z = complex(x(1, :), x(2, :)).';
        end

        function z = get.SynchronousPhasors(obj)
            speeds = obj.Components(:, 2) .* obj.Nominal(obj.Components(:, 3));
            z = obj.Phasors .* exp(-2i * pi * speeds * obj.Time);
        end

        function a = get.Amplitudes(obj), a = abs(obj.Phasors); end

        function d = get.AmplitudeDeviations(obj)
            z = obj.Phasors;
            d = Inf(size(z));
            for i = 1:numel(z)
                P = obj.phasorCovariance(i);
                if ~P.IsFinite, continue; end
                if z(i) == 0, d(i) = norm(P.Root); else, d(i) = norm([real(z(i)), imag(z(i))] * P.Root) / abs(z(i)); end
            end
        end

        function f = get.Frequencies(obj)
            f = obj.Nominal;
            if obj.Unknown, f = obj.Mean(1:obj.Unknown); end
        end

        function d = get.FrequencyDeviations(obj)
            d = zeros(size(obj.Nominal));
            if obj.Unknown, s = obj.Covariance.deviations(); d = s(1:obj.Unknown); end
        end

        function y = get.Signal(obj)
            y = nuga.filtering.PolyphaseTracker.signalMatrix(obj.Components, obj.Phases, obj.Unknown) * obj.Mean;
        end

        function P = phasorCovariance(obj, index)
            %PHASORCOVARIANCE The covariance of [real(z); imag(z)] for one component.
            P = obj.Covariance.block(obj.Unknown + 2 * index + (-1:0));
        end

        function [z, P] = phasePhasors(obj, harmonic, tone)
            %PHASEPHASORS The phasor of each phase at one frequency, and the covariance of [real; imag] of these n numbers.
            %   [z, P] = e.phasePhasors()                  the fundamental of the first tone
            %   [z, P] = e.phasePhasors(harmonic, tone)
            %
            %   The phasors describe the ellipse of this frequency in the space of the phases.
            if nargin < 2, harmonic = 1; end
            if nargin < 3, tone = 1; end
            used = obj.Components(:, 2) == harmonic & obj.Components(:, 3) == tone;
            M = nuga.filtering.PolyphaseTracker.phaseMatrix(obj.Components, obj.Phases, obj.Unknown, used);
            v = M * obj.Mean;
            z = complex(v(1:obj.Phases), v(obj.Phases + 1:end));
            P = obj.Covariance.map(M);
        end
    end
end
